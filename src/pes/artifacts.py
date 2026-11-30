"""Read-only access to the outputs of the optimization notebook, and the PES export tree.

This is the only module that knows the layout and keys of the optimization artifacts
(``results/<prefix>/QCNN1D_KKT/iet*/ieta*/v*/``). If they change, only this module changes.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd

from src.pes.data import DEFAULT_DATASET_PREFIX, repo_root

OPTIMIZATION_MODEL_NAME = "QCNN1D_KKT"
PES_MODEL_NAME = "PES_Ringer"
LAYER_ORDER = ("conv1d_1", "dense_1", "output_dense")


def region_dir(
    results_root: str, dataset_prefix: str, model_name: str, iet: int, ieta: int, version: int
) -> str:
    """``<results_root>/<prefix>/<model>/iet<iet>/ieta<ieta>/v<version>`` (Jubiaba layout)."""
    return os.path.join(results_root, dataset_prefix, model_name, f"iet{iet}", f"ieta{ieta}", f"v{version}")


@dataclass
class PESExportDirs:
    """Output folders of the PES analyses, beside (never inside) the optimization outputs."""

    base_dir: str
    plots_dir: str = field(init=False)
    metadata_dir: str = field(init=False)
    evaluation_dir: str = field(init=False)

    def __post_init__(self):
        self.plots_dir = os.path.join(self.base_dir, "plots")
        self.metadata_dir = os.path.join(self.base_dir, "metadata")
        self.evaluation_dir = os.path.join(self.base_dir, "evaluation")
        for d in (self.plots_dir, self.metadata_dir, self.evaluation_dir):
            os.makedirs(d, exist_ok=True)

    def plot(self, name: str) -> str:
        return os.path.join(self.plots_dir, name)

    def metadata(self, name: str) -> str:
        return os.path.join(self.metadata_dir, name)

    def evaluation(self, name: str) -> str:
        return os.path.join(self.evaluation_dir, name)


def pes_export_dirs(
    version: int,
    results_root: Optional[str] = None,
    dataset_prefix: str = DEFAULT_DATASET_PREFIX,
    iet: int = 5,
    ieta: int = 0,
) -> PESExportDirs:
    root = results_root or os.path.join(repo_root(), "results")
    return PESExportDirs(region_dir(root, dataset_prefix, PES_MODEL_NAME, iet, ieta, version))


@dataclass(frozen=True)
class OptimizationArtifacts:
    """What the PES analyses use from the optimization run of one region."""

    source_dir: str
    w_bits: Dict[str, int]
    a_bits: Dict[str, int]
    input_bits: Optional[int]
    reference_w_bits: Dict[str, int]
    weight_integer_bits: Dict[str, int]
    qat: Dict[str, Any]
    cv_confirmed: bool
    seed: Optional[int]
    paired_cv: Optional[pd.DataFrame]
    evaluation_summary: Optional[pd.DataFrame]
    cv_results: Optional[pd.DataFrame] = None
    cnn_macs: Optional[int] = None
    sp_tolerance: Optional[float] = None
    lut: Dict[str, float] = field(default_factory=dict)

    @property
    def allocation_label(self) -> str:
        return allocation_label(self.w_bits)


def allocation_label(w_bits: Dict[str, int]) -> str:
    """'5-3-6' for {conv1d_1: 5, dense_1: 3, output_dense: 6}."""
    return "-".join(str(int(w_bits[name])) for name in LAYER_ORDER if name in w_bits)


def _read_csv(path: str) -> Optional[pd.DataFrame]:
    return pd.read_csv(path) if os.path.isfile(path) else None


def load_optimization_artifacts(
    version: int = 2,
    results_root: Optional[str] = None,
    dataset_prefix: str = DEFAULT_DATASET_PREFIX,
    iet: int = 5,
    ieta: int = 0,
    model_name: str = OPTIMIZATION_MODEL_NAME,
) -> OptimizationArtifacts:
    """Allocation confirmed by the paired cross-validation and the related results.

    The weight bits are ``cv_confirmation.w_bits`` (the allocation that passed the paired CV),
    falling back to ``integer_bits`` for runs without that confirmation.
    """
    root = results_root or os.path.join(repo_root(), "results")
    base = region_dir(root, dataset_prefix, model_name, iet, ieta, version)
    kkt_path = os.path.join(base, "metadata", "kkt_allocation_results.json")
    if not os.path.isfile(kkt_path):
        raise FileNotFoundError(f"{kkt_path} not found: run the optimization notebook for this region first")
    with open(kkt_path, encoding="utf-8") as f:
        kkt = json.load(f)

    confirmation = kkt.get("cv_confirmation") or {}
    w_bits = confirmation.get("w_bits") or kkt["integer_bits"]
    reference = (kkt.get("selection") or {}).get("reference_8bit") or {}

    seed, cnn_macs = None, None
    repro_path = os.path.join(base, "metadata", "reproducibility_metadata.json")
    if os.path.isfile(repro_path):
        with open(repro_path, encoding="utf-8") as f:
            repro = json.load(f)
        seed = repro.get("seed")
        cnn_macs = _cnn_macs(repro)

    return OptimizationArtifacts(
        source_dir=base,
        w_bits={k: int(v) for k, v in w_bits.items()},
        a_bits={k: int(v) for k, v in (kkt.get("activation_bits") or {}).items()},
        input_bits=kkt.get("input_bits"),
        reference_w_bits={k: int(v) for k, v in (reference.get("w_bits") or {n: 8 for n in LAYER_ORDER}).items()},
        weight_integer_bits={k: int(v) for k, v in (kkt.get("weight_integer_bits") or {}).items()},
        qat=dict(kkt.get("qat") or {}),
        cv_confirmed=bool(confirmation),
        seed=seed,
        paired_cv=_read_csv(os.path.join(base, "metadata", "paired_cv_comparison.csv")),
        evaluation_summary=_read_csv(os.path.join(base, "evaluation", "region_evaluation_summary.csv")),
        cv_results=_read_csv(os.path.join(base, "metadata", "cross_validation_results.csv")),
        cnn_macs=cnn_macs,
        sp_tolerance=(kkt.get("selection") or {}).get("sp_tolerance"),
        lut=_lut(reference, _read_csv(os.path.join(base, "evaluation", "region_evaluation_summary.csv"))),
    )


def _lut(reference_8bit: Dict[str, Any], evaluation_summary: Optional[pd.DataFrame]) -> Dict[str, float]:
    """LUTs of the uniform 8-bit reference (calibrated cost model) and of the exported KKT model (trained weights)."""
    out = {}
    if (reference_8bit.get("resources") or {}).get("LUT") is not None:
        out["u8"] = float(reference_8bit["resources"]["LUT"])
    if evaluation_summary is not None and "vu13p_LUT" in evaluation_summary.columns:
        out["kkt"] = float(evaluation_summary["vu13p_LUT"].iloc[0])
    return out


def _cnn_macs(repro: Dict[str, Any]) -> Optional[int]:
    """MACs of the CNN layers (operation_count of conv1d_1, dense_1 and output_dense in the qtools profile)."""
    try:
        layers = repro["extra_config"]["hardware_fp32"]["qtools_vu13p_detailed"]["qtools_profile"]["layers"]
        return int(sum(layers[name]["operation_count"] for name in LAYER_ORDER))
    except (KeyError, TypeError):
        return None
