"""SP index, ROC knee and fixed-threshold evaluation without TensorFlow.

Same definitions as ``src.metrics.compute_sp_with_threshold`` and ``src.metrics.sp_at_threshold``
(tests/test_pes_sp.py checks that they agree), kept here so the statistical modules can be used
and tested without importing TensorFlow.
"""

from typing import Tuple

import numpy as np
from sklearn.metrics import roc_curve


def sp_index(pd_: np.ndarray, fa: np.ndarray) -> np.ndarray:
    """SP = sqrt( sqrt(PD (1 - FA)) * (PD + 1 - FA) / 2 ), elementwise."""
    pd_ = np.asarray(pd_, dtype=float)
    fa = np.asarray(fa, dtype=float)
    geometric = np.sqrt(np.clip(pd_ * (1.0 - fa), 0.0, 1.0))
    arithmetic = 0.5 * (pd_ + (1.0 - fa))
    return np.sqrt(geometric * arithmetic)


def sp_knee(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float, float, float]:
    """(SP, PD, FA, threshold) at the ROC point of maximum SP."""
    fa, pd_, thresholds = roc_curve(np.asarray(y_true).ravel(), np.asarray(scores).ravel())
    sp = sp_index(pd_, fa)
    knee = int(np.nanargmax(sp))
    return float(sp[knee]), float(pd_[knee]), float(fa[knee]), float(thresholds[knee])


def sp_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Tuple[float, float, float]:
    """(SP, PD, FA) accepting the events with score >= threshold (threshold fixed beforehand)."""
    y_true = np.asarray(y_true).ravel()
    accept = np.asarray(scores).ravel() >= threshold
    pd_ = float(np.mean(accept[y_true == 1]))
    fa = float(np.mean(accept[y_true == 0]))
    return float(sp_index(pd_, fa)), pd_, fa


def sp_train_test(
    y_train: np.ndarray, s_train: np.ndarray, y_test: np.ndarray, s_test: np.ndarray
) -> dict:
    """Knee chosen on the training scores and applied to the test scores (no test-set tuning)."""
    sp_tr, pd_tr, fa_tr, threshold = sp_knee(y_train, s_train)
    sp_te, pd_te, fa_te = sp_at_threshold(y_test, s_test, threshold)
    return {
        "sp_train": sp_tr, "pd_train": pd_tr, "fa_train": fa_tr, "threshold": threshold,
        "sp_test": sp_te, "pd_test": pd_te, "fa_test": fa_te,
    }


# ATLAS electron working points: target detection probability of each operating point
WORKING_POINTS = {"Tight": 0.96, "Medium": 0.975, "Loose": 0.985}


def threshold_at_pd(y_true: np.ndarray, scores: np.ndarray, pd_target: float) -> float:
    """Highest threshold whose acceptance (score >= threshold) keeps at least ``pd_target`` of the signal.

    With the n1 signal scores sorted, k = floor((1 - pd_target) n1) of them may fall below the
    threshold, so it is the (k+1)-th smallest signal score.
    """
    s1 = np.sort(np.asarray(scores).ravel()[np.asarray(y_true).ravel() == 1])
    k = int(np.floor((1.0 - pd_target) * len(s1) + 1e-9))
    return float(s1[min(k, len(s1) - 1)])


def roc_at_pfa(y_true: np.ndarray, scores: np.ndarray, pfa_grid: np.ndarray) -> np.ndarray:
    """Empirical P_D at each P_FA of the grid: the best operating point with FA <= P_FA (staircase ROC)."""
    fa, pd_, _ = roc_curve(np.asarray(y_true).ravel(), np.asarray(scores).ravel(), drop_intermediate=False)
    idx = np.searchsorted(fa, np.asarray(pfa_grid, dtype=float), side="right") - 1
    return pd_[np.clip(idx, 0, len(pd_) - 1)]
