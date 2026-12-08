"""Per-event predictions of the CNN1D models of notebook 01, reproduced fold by fold.

Notebook 01 exports per-fold metrics but not the per-event scores of every model (the FP32 and 8-bit
fold models are not saved). The uncertainty and McNemar analyses need them, so this module retrains the
paired cross-validation with the same functions (``src.training``), data, folds, seeds and settings:

    for each fold k:  FP32 warm start (seed 42 + k)  ->  QAT uniform 8 bits  and  QAT KKT allocation,

each QAT warm-started from the fold's FP32, with the weight quantizer range from the warm start and the
checkpoint restricted to well-calibrated epochs. Every training reseeds Python/NumPy/TensorFlow and op
determinism is enabled, so the result does not depend on the order of the trainings; it is checked
against ``paired_cv_comparison.csv`` (``reproduction_check``).

The scores are cached in an .npz keyed by the configuration, so the notebook only retrains when the
data or the allocation change.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.pes.sp import sp_at_threshold, sp_knee

EPOCHS_CV = 25  # EPOCHS_CV of scripts/generate_notebook.py (not exported by notebook 01)
MODEL_KEYS = ("fp32", "u8", "kkt")


@dataclass
class CNNPredictions:
    """Validation and holdout scores of each CNN1D model in each fold."""

    val_scores: Dict[str, List[np.ndarray]]
    holdout_scores: Dict[str, List[np.ndarray]]
    config: Dict = field(default_factory=dict)

    @property
    def n_folds(self) -> int:
        return len(next(iter(self.holdout_scores.values())))

    def save(self, path: str) -> None:
        arrays = {}
        for key in self.holdout_scores:
            for k, (sv, sh) in enumerate(zip(self.val_scores[key], self.holdout_scores[key]), start=1):
                arrays[f"{key}_val_{k}"] = sv
                arrays[f"{key}_holdout_{k}"] = sh
        np.savez_compressed(path, config=json.dumps(self.config, sort_keys=True), **arrays)

    @classmethod
    def load(cls, path: str) -> "CNNPredictions":
        z = np.load(path)
        config = json.loads(str(z["config"]))
        keys = sorted({name.rsplit("_", 2)[0] for name in z.files if name != "config"})
        n = len([name for name in z.files if name.startswith(f"{keys[0]}_holdout_")])
        val = {key: [z[f"{key}_val_{k}"] for k in range(1, n + 1)] for key in keys}
        ho = {key: [z[f"{key}_holdout_{k}"] for k in range(1, n + 1)] for key in keys}
        return cls(val, ho, config)


def prediction_config(
    X_dev: np.ndarray, X_holdout: np.ndarray, w_bits: Dict[str, int], a_bits: Dict[str, int], input_bits: Optional[int],
    qat_learning_rate: float, max_loss_ratio: Optional[float], epochs: int, seed: int, n_folds: int,
) -> Dict:
    """Everything the cached scores depend on (data fingerprint included)."""
    return {
        "w_bits": {k: int(v) for k, v in w_bits.items()}, "a_bits": {k: int(v) for k, v in a_bits.items()},
        "input_bits": input_bits, "qat_learning_rate": float(qat_learning_rate),
        "max_loss_ratio": None if max_loss_ratio is None else float(max_loss_ratio),
        "epochs": int(epochs), "seed": int(seed), "n_folds": int(n_folds),
        "n_dev": int(len(X_dev)), "n_holdout": int(len(X_holdout)),
        "dev_checksum": float(np.round(np.asarray(X_dev, dtype=np.float64).sum(), 6)),
        "holdout_checksum": float(np.round(np.asarray(X_holdout, dtype=np.float64).sum(), 6)),
    }


def reproduce_paired_cv(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_holdout: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    w_bits: Dict[str, int],
    a_bits: Dict[str, int],
    input_bits: Optional[int],
    qat_learning_rate: float,
    max_loss_ratio: Optional[float],
    epochs: int = EPOCHS_CV,
    seed: int = 42,
    version: int = 2,
    verbose: bool = True,
) -> CNNPredictions:
    """Retrains FP32, uniform 8-bit and the allocation ``w_bits`` on each fold (float32 inputs of notebook 01)."""
    import tensorflow as tf

    from src.metrics import CONFIG_VERSOES
    from src.training import train_fp32, train_qat

    tf.config.experimental.enable_op_determinism()
    cfg = CONFIG_VERSOES[version]
    arch = {"input_dim": cfg["input_dim"], "filters": cfg["filters"], "kernel": cfg["kernel"], "dense_units": cfg["dense_units"]}
    w_8bit = {name: 8 for name in w_bits}
    qat = dict(learning_rate=qat_learning_rate, range_from_warm_start=True, max_loss_ratio=max_loss_ratio)

    val: Dict[str, List[np.ndarray]] = {k: [] for k in MODEL_KEYS}
    ho: Dict[str, List[np.ndarray]] = {k: [] for k in MODEL_KEYS}
    for fold, (tr, va) in enumerate(folds, start=1):
        X_tr, y_tr, X_va, y_va = X_dev[tr], y_dev[tr], X_dev[va], y_dev[va]
        fp32, _, _ = train_fp32(arch, X_tr, y_tr, X_va, y_va, epochs=epochs, seed=seed + fold)
        u8, _, _ = train_qat(arch, w_8bit, a_bits, input_bits, fp32, X_tr, y_tr, X_va, y_va, epochs=epochs,
                             seed=seed + fold, **qat)
        kkt, _, _ = train_qat(arch, w_bits, a_bits, input_bits, fp32, X_tr, y_tr, X_va, y_va, epochs=epochs,
                              seed=seed + fold, **qat)
        for key, model in (("fp32", fp32), ("u8", u8), ("kkt", kkt)):
            val[key].append(model.predict(X_va, batch_size=4096, verbose=0).ravel())
            ho[key].append(model.predict(X_holdout, batch_size=4096, verbose=0).ravel())
        if verbose:
            sps = {k: sp_knee(y_va, val[k][-1])[0] * 100 for k in MODEL_KEYS}
            print(f"[fold {fold}] SP_val FP32 {sps['fp32']:.2f}% | 8 bits {sps['u8']:.2f}% | KKT {sps['kkt']:.2f}%")
    return CNNPredictions(val, ho)


def load_or_reproduce(path: str, config: Dict, reproduce_kwargs: Dict, force: bool = False) -> Tuple[CNNPredictions, bool]:
    """Cached scores if ``path`` holds the same configuration, otherwise retrain and save. Returns (scores, from_cache)."""
    if not force and os.path.isfile(path):
        cached = CNNPredictions.load(path)
        if cached.config == json.loads(json.dumps(config, sort_keys=True)):
            return cached, True
    pred = reproduce_paired_cv(**reproduce_kwargs)
    pred.config = config
    pred.save(path)
    return pred, False


def reproduction_check(pred: CNNPredictions, y_dev: np.ndarray, y_holdout: np.ndarray,
                       folds: Sequence[Tuple[np.ndarray, np.ndarray]], paired_cv: pd.DataFrame) -> pd.DataFrame:
    """Reproduced SP (validation knee, and holdout at the validation threshold) next to notebook 01's values."""
    ref = paired_cv.set_index("fold")
    rows = []
    for k, (_, va) in enumerate(folds, start=1):
        for key in MODEL_KEYS:
            sp_val, _, _, thr = sp_knee(y_dev[va], pred.val_scores[key][k - 1])
            sp_ho = sp_at_threshold(y_holdout, pred.holdout_scores[key][k - 1], thr)[0]
            ref_val, ref_ho = float(ref.loc[k, f"sp_val_{key}"]), float(ref.loc[k, f"sp_holdout_{key}"])
            rows.append({"fold": k, "model": key, "sp_val": sp_val, "sp_val_notebook01": ref_val,
                         "sp_holdout": sp_ho, "sp_holdout_notebook01": ref_ho,
                         "abs_diff_val": abs(sp_val - ref_val), "abs_diff_holdout": abs(sp_ho - ref_ho)})
    return pd.DataFrame(rows)
