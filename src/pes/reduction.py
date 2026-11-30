"""Dimensionality reduction of the rings: PCA and Principal Components of Discrimination (PCD).

PCA keeps the directions of largest total variance, without looking at the labels. PCD keeps the
directions that separate electrons from jets, extracted one at a time, each orthogonal to the
previous ones:

* ``fit_pcd_fisher`` - linear PCD (Foley-Sammon). Direction k maximizes the Fisher criterion
  J(w) = (w^T Delta s)^2 / (w^T S_w w) subject to w orthogonal to w_1 .. w_{k-1}; the solution is
  closed-form,

      w_k  proportional to  S_w^-1 [ Delta s - D (D^T S_w^-1 D)^-1 D^T S_w^-1 Delta s ],   D = [w_1 .. w_{k-1}],

  and w_1 is the Fisher direction S_w^-1 Delta s.
* ``fit_pcd_logistic`` - PCD by deflation, as in the neural PCD of the Ringer literature with a
  single sigmoid neuron per step: a logistic regression is fitted on the data projected onto the
  orthogonal complement of the previous directions, and its weight vector is the next component.

With rows on the simplex all these directions are orthogonal to 1 (the null direction of the
covariance), so at most M - 1 components are extracted.

Each reduced representation is scored by a Fisher discriminant fitted on the training folds and
applied to the validation fold, with the SP threshold chosen on the training scores. The holdout set
is not used here.
"""

import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.pes.covariance import class_means, null_space, pooled_covariance, sample_covariance, tikhonov
from src.pes.detection import fit_fisher
from src.pes.sp import sp_train_test


@dataclass
class LinearProjection:
    """z = components[:k] (x - mean); components are orthonormal rows."""

    method: str
    components: np.ndarray
    mean: np.ndarray
    score: np.ndarray
    score_name: str

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    def transform(self, X: np.ndarray, k: Optional[int] = None) -> np.ndarray:
        k = self.n_components if k is None else k
        return (np.asarray(X, dtype=float) - self.mean) @ self.components[:k].T


def _orthogonalize(v: np.ndarray, D: np.ndarray) -> np.ndarray:
    for _ in range(2):  # classical Gram-Schmidt twice is stable to machine precision
        v = v - D @ (D.T @ v)
    return v


def _fisher_criterion(v: np.ndarray, delta: np.ndarray, Sw: np.ndarray) -> float:
    return float((v @ delta) ** 2 / (v @ Sw @ v))


def fit_pca(X: np.ndarray, y=None, n_components: Optional[int] = None) -> LinearProjection:
    """Eigenvectors of the total covariance in decreasing eigenvalue order (score = eigenvalue).

    Each component's sign makes its largest-magnitude entry positive.
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    eig, vec = np.linalg.eigh(sample_covariance(X))
    order = np.argsort(eig)[::-1]
    eig, vec = np.clip(eig[order], 0.0, None), vec[:, order]
    signs = np.sign(vec[np.argmax(np.abs(vec), axis=0), np.arange(vec.shape[1])])
    vec = vec * np.where(signs == 0, 1.0, signs)
    k = vec.shape[1] if n_components is None else min(n_components, vec.shape[1])
    return LinearProjection("PCA", vec[:, :k].T, mean, eig[:k], "explained_variance")


def fit_pcd_fisher(
    X: np.ndarray, y: np.ndarray, n_components: Optional[int] = None, alpha: float = 1e-6, null_rtol: float = 1e-12
) -> LinearProjection:
    """Linear PCD (Foley-Sammon) with S_w the Tikhonov-regularized pooled covariance (score = J(w_k)).

    The directions are kept in the range of the unregularized S_w (its null space - the direction 1
    for rings on the simplex - carries no variance and no information), so at most rank(S_w)
    components are returned. Without this, the round-off of Delta s along 1, amplified by 1/eps,
    would leak into the last components.
    """
    X = np.asarray(X, dtype=float)
    s1, s0 = class_means(X, y)
    delta = s1 - s0
    Sw_raw = pooled_covariance(X, y)
    N = null_space(Sw_raw, null_rtol)
    Sw = tikhonov(Sw_raw, alpha)
    eig, vec = np.linalg.eigh(Sw)
    Sw_inv = (vec / eig) @ vec.T
    Sinv_d = Sw_inv @ delta
    M = X.shape[1]
    k_max = M - N.shape[1] if n_components is None else min(n_components, M - N.shape[1])

    D = np.zeros((M, 0))
    crit: List[float] = []
    for _ in range(k_max):
        if D.shape[1] == 0:
            v = Sinv_d.copy()
        else:
            SD = Sw_inv @ D
            v = Sinv_d - SD @ np.linalg.solve(D.T @ SD, D.T @ Sinv_d)
        v = _orthogonalize(v, np.column_stack([D, N]))
        norm = np.linalg.norm(v)
        if norm == 0:
            break
        v /= norm
        if v @ delta < 0:
            v = -v
        D = np.column_stack([D, v])
        crit.append(_fisher_criterion(v, delta, Sw))
    return LinearProjection("PCD (Fisher)", D.T, X.mean(axis=0), np.array(crit), "fisher_criterion")


def fit_pcd_logistic(
    X: np.ndarray,
    y: np.ndarray,
    n_components: Optional[int] = None,
    C: float = 1e4,
    alpha: float = 1e-6,
    max_iter: int = 5000,
    rtol: float = 1e-6,
    null_rtol: float = 1e-12,
) -> LinearProjection:
    """PCD by deflation with a logistic regression per component (score = Fisher criterion J(w_k)).

    The data are divided by one global scale before each fit; an isotropic scale does not change the
    direction of the weight vector and keeps the solver well conditioned (L1-normalized rings are
    ~1e-2). The weak L2 penalty (large C) sets to zero the weight along the deflated directions,
    which carry no variance; the null space of the covariance (direction 1 on the simplex) is
    removed explicitly, as in ``fit_pcd_fisher``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    mean = X.mean(axis=0)
    Xc = X - mean
    scale = float(Xc.std()) or 1.0
    s1, s0 = class_means(X, y)
    delta = s1 - s0
    Sw_raw = pooled_covariance(X, y)
    N = null_space(Sw_raw, null_rtol)
    Sw = tikhonov(Sw_raw, alpha)
    M = X.shape[1]
    k_max = M - N.shape[1] if n_components is None else min(n_components, M - N.shape[1])

    D = np.zeros((M, 0))
    crit: List[float] = []
    first_norm = None
    for _ in range(k_max):
        Xk = Xc - (Xc @ D) @ D.T
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(C=C, max_iter=max_iter).fit(Xk / scale, y)
        v = _orthogonalize(clf.coef_.ravel().astype(float), np.column_stack([D, N]))
        norm = np.linalg.norm(v)
        first_norm = norm if first_norm is None else first_norm
        if norm <= rtol * first_norm:
            break
        v /= norm
        if v @ delta < 0:
            v = -v
        D = np.column_stack([D, v])
        crit.append(_fisher_criterion(v, delta, Sw))
    return LinearProjection("PCD (logística)", D.T, mean, np.array(crit), "fisher_criterion")


Fitter = Callable[[np.ndarray, np.ndarray, Optional[int]], LinearProjection]


def _score_metrics(y_train, s_train, y_eval, s_eval) -> Dict[str, float]:
    """SP (threshold chosen on the training scores), AUC and deflection of the evaluation scores.

    d2_eval is the deflection (m1 - m0)^2 / pooled variance of the scores on the evaluation data,
    which equals d^2 for Gaussian classes with a common covariance and a Fisher score.
    """
    r = sp_train_test(y_train, s_train, y_eval, s_eval)
    y_eval = np.asarray(y_eval).ravel()
    e, j = s_eval[y_eval == 1], s_eval[y_eval == 0]
    pooled_var = ((len(e) - 1) * e.var(ddof=1) + (len(j) - 1) * j.var(ddof=1)) / (len(e) + len(j) - 2)
    return {
        "d2_eval": float((e.mean() - j.mean()) ** 2 / pooled_var),
        "sp_train": r["sp_train"],
        "sp_eval": r["sp_test"],
        "pd_eval": r["pd_test"],
        "fa_eval": r["fa_test"],
        "auc_eval": float(roc_auc_score(y_eval, s_eval)),
    }


def evaluate_linear(
    Z_train: np.ndarray, y_train: np.ndarray, Z_eval: np.ndarray, y_eval: np.ndarray, alpha: float = 1e-6
) -> Dict[str, float]:
    """Fisher discriminant fitted on (Z_train, y_train) and scored on (Z_eval, y_eval).

    d2_train is the Mahalanobis distance on the training data (optimistic); see ``_score_metrics``
    for the evaluation metrics.
    """
    fd = fit_fisher(Z_train, y_train, alpha)
    return {"n_features": int(Z_train.shape[1]), "d2_train": fd.d2,
            **_score_metrics(y_train, fd.scores(Z_train), y_eval, fd.scores(Z_eval))}


def evaluate_logistic(
    Z_train: np.ndarray, y_train: np.ndarray, Z_eval: np.ndarray, y_eval: np.ndarray, C: float = 1e4, max_iter: int = 5000
) -> Dict[str, float]:
    """Linear logistic regression fitted on (Z_train, y_train) and scored on (Z_eval, y_eval).

    Also a linear detector (one MAC per input), but fitted by maximum likelihood of the labels instead
    of from the first two moments: it does not assume Gaussian classes with a common covariance, so
    the gap to ``evaluate_linear`` measures what that assumption costs. The inputs are divided by one
    global scale (direction unchanged; better conditioning). d2_train is NaN.
    """
    scale = float(np.asarray(Z_train).std()) or 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=C, max_iter=max_iter).fit(Z_train / scale, np.asarray(y_train).ravel())
    s_tr, s_ev = clf.decision_function(Z_train / scale), clf.decision_function(Z_eval / scale)
    return {"n_features": int(Z_train.shape[1]), "d2_train": np.nan, **_score_metrics(y_train, s_tr, y_eval, s_ev)}


CLASSIFIERS = {"Fisher": "fisher", "Logística": "logistic"}


def cross_validated_reduction(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    fitters: Dict[str, Fitter],
    ks: Sequence[int],
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 1e-6,
) -> pd.DataFrame:
    """SP, AUC and d^2 of the Fisher discriminant on the first k components, per method, fold and k.

    Each projection is fitted on the training part of the fold only. All methods are nested (the
    first k components do not depend on how many are extracted), so one fit per fold serves every k.
    """
    rows = []
    k_max = int(max(ks))
    for fold, (tr, va) in enumerate(folds, start=1):
        for name, fit in fitters.items():
            proj = fit(X_dev[tr], y_dev[tr], k_max)
            for k in ks:
                if k > proj.n_components:
                    continue
                metrics = evaluate_linear(proj.transform(X_dev[tr], k), y_dev[tr], proj.transform(X_dev[va], k), y_dev[va], alpha)
                rows.append({"method": name, "fold": fold, "k": int(k), **metrics})
    return pd.DataFrame(rows)


def evaluate_representations(
    representations: Dict[str, Tuple[np.ndarray, Optional[Fitter], Optional[int]]],
    y_dev: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 1e-6,
    classifiers: Sequence[str] = ("Fisher",),
) -> pd.DataFrame:
    """Linear detectors on several representations of the same dev events, per fold.

    ``representations`` maps a name to (X_dev in that representation, optional projection fitter,
    number of components). With a fitter the projection is fitted on the training part of each fold.
    ``classifiers`` lists 'Fisher' and/or 'Logística' (column ``classifier``).
    """
    rows = []
    for fold, (tr, va) in enumerate(folds, start=1):
        for name, (X, fit, k) in representations.items():
            if fit is None:
                Z_tr, Z_va = X[tr], X[va]
            else:
                proj = fit(X[tr], y_dev[tr], k)
                Z_tr, Z_va = proj.transform(X[tr], k), proj.transform(X[va], k)
            for clf in classifiers:
                if CLASSIFIERS[clf] == "fisher":
                    metrics = evaluate_linear(Z_tr, y_dev[tr], Z_va, y_dev[va], alpha)
                else:
                    metrics = evaluate_logistic(Z_tr, y_dev[tr], Z_va, y_dev[va])
                rows.append({"representation": name, "classifier": clf, "fold": fold, **metrics})
    return pd.DataFrame(rows)


def summarize_folds(df: pd.DataFrame, by: Sequence[str], metrics: Sequence[str] = ("sp_eval", "auc_eval", "d2_eval")) -> pd.DataFrame:
    """Mean and standard deviation (ddof = 1) over folds of each metric."""
    agg = df.groupby(list(by), sort=False)[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()
