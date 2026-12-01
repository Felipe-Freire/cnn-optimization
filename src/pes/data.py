"""Ringer data for the PES analyses: the 100 raw rings, the v0/v2 views and the split of notebook 01.

The events, the class balancing and the dev/holdout split are the ones of
``notebooks/01_quantized_cnn1d_optimization.ipynb`` (``scripts/generate_notebook.py``, section 1):
the first ``ns = min(N_electrons, N_jets)`` events of each class, electrons stacked before jets,
and a stratified 80/20 split with ``random_state=42``. The split is drawn on the event indices, so
every view (v0 = 100 rings, v2 = 25 rings) uses the same events in dev and holdout, and the v2
float32 view is equal to the ``X_dev``/``X_holdout`` of notebook 01.

Ring slicing and the L1 normalization come from ``src.metrics`` (imported lazily, since that module
imports TensorFlow), so there is a single definition of both in the project.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

DEFAULT_DATASET_PREFIX = "mc21_13p6TeV.Zee.JF17.2sigma.5M"
RING_COLUMN_PREFIX = "trig_L2_cl_ring_"
SEED = 42
HOLDOUT_FRACTION = 0.20
N_SPLITS = 5
CLASS_NAMES = {1: "Elétron", 0: "Jato"}


def _metrics():
    from src import metrics  # TensorFlow import happens here, only when the rings are sliced

    return metrics


def repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def default_data_dir() -> str:
    """``RINGER_DATA_DIR`` if set, else ``<repo>/data`` (same rule as notebook 01)."""
    return os.environ.get("RINGER_DATA_DIR", os.path.join(repo_root(), "data"))


def region_file(data_dir: str, dataset_prefix: str, iet: int, ieta: int) -> str:
    return os.path.join(data_dir, f"{dataset_prefix}.et{iet}_eta{ieta}.h5")


def ring_structure(version: int) -> Dict[str, int]:
    """Rings per calorimeter layer in ``version`` (v0: 8/64/8/8/4/4/4, v2: 2/16/2/2/1/1/1)."""
    metrics = _metrics()
    fator = metrics.CONFIG_VERSOES[version]["fator"]
    return {layer: n // fator for layer, n in metrics.ESTRUTURA_BASE.items()}


def ring_layers(version: int) -> np.ndarray:
    """Layer name of each ring of ``version``, in ring order."""
    return np.array([layer for layer, n in ring_structure(version).items() for _ in range(n)])


def layer_boundaries(version: int) -> List[Tuple[str, int, int]]:
    """(layer, first ring, one past the last ring) of each layer of ``version``."""
    out, start = [], 0
    for layer, n in ring_structure(version).items():
        out.append((layer, start, start + n))
        start += n
    return out


def version_indices_in_v0(version: int) -> np.ndarray:
    """Positions, among the 100 rings of v0, of the rings kept by ``version``."""
    return _metrics().slice_rings_by_version(np.arange(100)[None, :], version)[0][0].astype(int)


def split_indices(
    y: np.ndarray, holdout_fraction: float = HOLDOUT_FRACTION, seed: int = SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """(dev, holdout) indices of the stratified split of notebook 01.

    ``train_test_split(X, y, stratify=y, random_state=seed)`` only depends on ``y`` to choose the
    rows, so splitting ``arange(len(y))`` returns the rows (and order) it would give for any X.
    """
    idx = np.arange(len(y))
    idx_dev, idx_holdout = train_test_split(idx, test_size=holdout_fraction, stratify=y, random_state=seed)
    return idx_dev, idx_holdout


def dev_folds(y_dev: np.ndarray, n_splits: int = N_SPLITS, seed: int = SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(train, validation) index pairs over the dev set: the StratifiedKFold of notebook 01."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_dev)), y_dev))


@dataclass
class RingerRegion:
    """Balanced events of one (iet, ieta) region: raw 100 rings, labels and dev/holdout indices."""

    raw: np.ndarray
    y: np.ndarray
    idx_dev: np.ndarray
    idx_holdout: np.ndarray
    dataset_prefix: str = DEFAULT_DATASET_PREFIX
    iet: int = 5
    ieta: int = 0
    seed: int = SEED
    _cache: Dict = field(default_factory=dict, repr=False)

    @property
    def n_events(self) -> int:
        return int(len(self.y))

    @property
    def n_per_class(self) -> int:
        return int(np.sum(self.y == 1))

    def rings(self, version: int, dtype=np.float64) -> np.ndarray:
        """Sliced and L1-normalized rings of all events.

        ``dtype=np.float32`` reproduces notebook 01 bit for bit (normalization in the stored dtype,
        then cast). The default float64 normalizes in double precision, so that each row sums to 1
        up to ~1e-16; the statistics use it, since the zero eigenvalue of the covariance (rows on
        the simplex) is only visible at that precision.
        """
        key = (version, np.dtype(dtype).str)
        if key not in self._cache:
            metrics = _metrics()
            raw = self.raw if np.dtype(dtype) == np.float32 else self.raw.astype(dtype)
            sliced, _ = metrics.slice_rings_by_version(raw, version)
            self._cache[key] = metrics.norm1(sliced).astype(dtype)
        return self._cache[key]

    def split(self, version: int, dtype=np.float64) -> Dict[str, np.ndarray]:
        """X/y of dev and holdout for ``version``."""
        X = self.rings(version, dtype)
        return {
            "X_dev": X[self.idx_dev], "y_dev": self.y[self.idx_dev],
            "X_holdout": X[self.idx_holdout], "y_holdout": self.y[self.idx_holdout],
        }

    def summary(self) -> Dict[str, int]:
        y_ho = self.y[self.idx_holdout]
        return {
            "n_events": self.n_events,
            "n_electrons": self.n_per_class,
            "n_jets": int(np.sum(self.y == 0)),
            "n_dev": int(len(self.idx_dev)),
            "n_holdout": int(len(self.idx_holdout)),
            "n_holdout_electrons": int(np.sum(y_ho == 1)),
            "n_holdout_jets": int(np.sum(y_ho == 0)),
        }


def build_region(
    signal_raw: np.ndarray,
    background_raw: np.ndarray,
    holdout_fraction: float = HOLDOUT_FRACTION,
    seed: int = SEED,
    **meta,
) -> RingerRegion:
    """Balances the classes (first ``ns`` events of each) and draws the dev/holdout split."""
    ns = min(len(signal_raw), len(background_raw))
    raw = np.vstack([signal_raw[:ns], background_raw[:ns]])
    y = np.concatenate([np.ones(ns, dtype=np.float32), np.zeros(ns, dtype=np.float32)])
    idx_dev, idx_holdout = split_indices(y, holdout_fraction, seed)
    return RingerRegion(raw=raw, y=y, idx_dev=idx_dev, idx_holdout=idx_holdout, seed=seed, **meta)


def load_region(
    data_dir: Optional[str] = None,
    dataset_prefix: str = DEFAULT_DATASET_PREFIX,
    iet: int = 5,
    ieta: int = 0,
    holdout_fraction: float = HOLDOUT_FRACTION,
    seed: int = SEED,
) -> RingerRegion:
    """Reads ``<dataset_prefix>.et<iet>_eta<ieta>.h5`` (key ``data``) as notebook 01 does."""
    path = region_file(data_dir or default_data_dir(), dataset_prefix, iet, ieta)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found; set RINGER_DATA_DIR to the directory with the .h5 files")
    df = pd.read_hdf(path, key="data")
    ring_columns = sorted(
        [c for c in df.columns if c.startswith(RING_COLUMN_PREFIX)], key=lambda c: int(c.split("_")[-1])
    )
    signal = df[df["target"] == 1][ring_columns].values
    background = df[df["target"] == 0][ring_columns].values
    return build_region(
        signal, background, holdout_fraction, seed, dataset_prefix=dataset_prefix, iet=iet, ieta=ieta
    )
