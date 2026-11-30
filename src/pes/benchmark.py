"""Holdout evaluation of the reference detectors with the protocol of notebook 01.

For each of the 5 folds of the dev set, a detector is fitted on the training part of the fold, its
thresholds are chosen on the validation part (SP knee and the ATLAS working points), and it is scored
on the isolated holdout set. This is how notebook 01 evaluates the CNN1D (FP32, 8-bit and the KKT
allocation are trained on the same folds), so the linear/quadratic references and the CNN can be
compared fold by fold on the same holdout events.

``cnn_holdout_reference`` reads the CNN results exported by notebook 01 (SP on the holdout per fold, and
P_D/P_FA of the KKT model); the per-event CNN scores are reproduced by ``src.pes.predictions``.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.pes.detection import equivalent_d
from src.pes.sp import WORKING_POINTS, roc_at_pfa, sp_at_threshold, sp_knee, threshold_at_pd

DetectorFit = Callable[[np.ndarray, np.ndarray], object]  # returns an object with .scores(X) and .n_macs


@dataclass
class HoldoutEvaluation:
    """Per-fold holdout metrics at the SP knee, at the working points, and the holdout scores."""

    knee: pd.DataFrame
    working_points: pd.DataFrame
    holdout_scores: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    models: Dict[str, List[object]] = field(default_factory=dict)

    def summary(self, metrics: Sequence[str] = ("sp_holdout", "pd_holdout", "fa_holdout", "d_eq_holdout", "auc_holdout")) -> pd.DataFrame:
        """Mean and standard deviation over folds per detector."""
        agg = self.knee.groupby(["detector", "n_macs"], sort=False)[list(metrics)].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        return agg.reset_index()

    def working_point_summary(self) -> pd.DataFrame:
        cols = ["pd_holdout", "fa_holdout", "d_eq_holdout"]
        agg = self.working_points.groupby(["detector", "working_point", "pd_target"], sort=False)[cols].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        return agg.reset_index()

    def mean_roc(self, detector: str, y_holdout: np.ndarray, pfa_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vertical average over folds of the holdout ROC (P_D at fixed P_FA) and its standard deviation."""
        curves = np.array([roc_at_pfa(y_holdout, s, pfa_grid) for s in self.holdout_scores[detector]])
        return curves.mean(axis=0), curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(len(pfa_grid))


def evaluate_on_holdout(
    detectors: Mapping[str, Tuple[np.ndarray, np.ndarray, DetectorFit]],
    y_dev: np.ndarray,
    y_holdout: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    working_points: Mapping[str, float] = WORKING_POINTS,
) -> HoldoutEvaluation:
    """Fit on each fold's training part, choose thresholds on its validation part, score the holdout.

    ``detectors`` maps a name to (X_dev, X_holdout, fit), where the two matrices are the dev and
    holdout events in the input representation of that detector.
    """
    y_dev = np.asarray(y_dev).ravel()
    y_holdout = np.asarray(y_holdout).ravel()
    knee_rows, wp_rows = [], []
    scores: Dict[str, List[np.ndarray]] = {name: [] for name in detectors}
    models: Dict[str, List[object]] = {name: [] for name in detectors}
    for fold, (tr, va) in enumerate(folds, start=1):
        for name, (X_dev, X_ho, fit) in detectors.items():
            det = fit(X_dev[tr], y_dev[tr])
            s_va, s_ho = det.scores(X_dev[va]), det.scores(X_ho)
            scores[name].append(s_ho)
            models[name].append(det)
            sp_va, pd_va, fa_va, thr = sp_knee(y_dev[va], s_va)
            sp_ho, pd_ho, fa_ho = sp_at_threshold(y_holdout, s_ho, thr)
            knee_rows.append({
                "detector": name, "fold": fold, "n_macs": int(det.n_macs), "threshold": thr,
                "sp_val": sp_va, "pd_val": pd_va, "fa_val": fa_va,
                "sp_holdout": sp_ho, "pd_holdout": pd_ho, "fa_holdout": fa_ho,
                "d_eq_holdout": float(equivalent_d(pd_ho, fa_ho)),
                "auc_holdout": float(roc_auc_score(y_holdout, s_ho)),
                "d2_train": float(getattr(det, "d2", np.nan)),
            })
            for wp, target in working_points.items():
                thr_wp = threshold_at_pd(y_dev[va], s_va, target)
                _, pd_wp_va, fa_wp_va = sp_at_threshold(y_dev[va], s_va, thr_wp)
                _, pd_wp, fa_wp = sp_at_threshold(y_holdout, s_ho, thr_wp)
                wp_rows.append({
                    "detector": name, "fold": fold, "working_point": wp, "pd_target": target, "threshold": thr_wp,
                    "pd_val": pd_wp_va, "fa_val": fa_wp_va, "pd_holdout": pd_wp, "fa_holdout": fa_wp,
                    "d_eq_holdout": float(equivalent_d(pd_wp, fa_wp)),
                })
    return HoldoutEvaluation(pd.DataFrame(knee_rows), pd.DataFrame(wp_rows), scores, models)


def cnn_holdout_reference(paired_cv: pd.DataFrame, cv_results: Optional[pd.DataFrame], n_macs: Optional[int],
                          allocation: str) -> pd.DataFrame:
    """Per-fold holdout results of the CNN1D from notebook 01 (threshold chosen on each fold's validation).

    SP for FP32, uniform 8 bits and the KKT allocation (``paired_cv_comparison.csv``); P_D, P_FA and
    d_eq only for the KKT models (``cross_validation_results.csv``).
    """
    rows = []
    kkt = cv_results.set_index("fold") if cv_results is not None else None
    for _, r in paired_cv.iterrows():
        fold = int(r["fold"])
        for label, col in [("CNN1D FP32", "sp_holdout_fp32"), ("CNN1D 8 bits", "sp_holdout_u8"),
                           (f"CNN1D KKT {allocation}", "sp_holdout_kkt")]:
            row = {"detector": label, "fold": fold, "n_macs": n_macs, "sp_holdout": float(r[col]),
                   "pd_holdout": np.nan, "fa_holdout": np.nan, "d_eq_holdout": np.nan}
            if col == "sp_holdout_kkt" and kkt is not None and fold in kkt.index:
                pd_ho = float(kkt.loc[fold, "pd_holdout_val_threshold"])
                fa_ho = float(kkt.loc[fold, "fa_holdout_val_threshold"])
                row.update({"pd_holdout": pd_ho, "fa_holdout": fa_ho, "d_eq_holdout": float(equivalent_d(pd_ho, fa_ho))})
            rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Mean, standard deviation and standard error of a_k - b_k over folds trained on the same data.

    Same definition as ``src.training.paired_difference`` (kept here without the TensorFlow import).
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    std = float(d.std(ddof=1)) if d.size > 1 else 0.0
    return {"mean": float(d.mean()), "std": std, "se": std / np.sqrt(d.size) if d.size else 0.0, "n": int(d.size)}


def paired_against(knee: pd.DataFrame, reference: str, metric: str = "sp_holdout") -> pd.DataFrame:
    """Paired difference (detector - reference) of ``metric`` over the folds, for every other detector."""
    pivot = knee.pivot(index="fold", columns="detector", values=metric)
    rows = []
    for det in pivot.columns:
        if det == reference:
            continue
        both = pivot[[det, reference]].dropna()
        rows.append({"detector": det, "reference": reference, **paired_difference(both[det], both[reference])})
    return pd.DataFrame(rows)


def operating_thresholds(y_dev: np.ndarray, folds: Sequence[Tuple[np.ndarray, np.ndarray]],
                         val_scores: Sequence[np.ndarray], working_points: Mapping[str, float] = WORKING_POINTS
                         ) -> List[Dict[str, float]]:
    """Per fold, the thresholds chosen on the fold's validation scores: 'Joelho' (SP knee) and each working point."""
    y_dev = np.asarray(y_dev).ravel()
    out = []
    for (_, va), s_va in zip(folds, val_scores):
        thr = {"Joelho": sp_knee(y_dev[va], s_va)[3]}
        thr.update({wp: threshold_at_pd(y_dev[va], s_va, target) for wp, target in working_points.items()})
        out.append(thr)
    return out
