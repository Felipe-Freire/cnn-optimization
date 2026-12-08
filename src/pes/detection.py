"""Detectors (Fisher, QDA, logistic), Mahalanobis distance and Gaussian detection theory.

Under x = s_i + n, n ~ N(0, C) for both hypotheses, the Neyman-Pearson likelihood-ratio test is
T(x) = (s1 - s0)^T C^-1 x compared with a threshold, and d^2 = (s1 - s0)^T C^-1 (s1 - s0).

Singular C. With rows on the simplex, C 1 = 0 and Delta s = s1 - s0 is orthogonal to 1. Writing
C = sum_i lambda_i u_i u_i^T (u_M = 1 / sqrt(M), lambda_M = 0),

    d^2(eps) = sum_{i < M} (u_i^T Delta s)^2 / (lambda_i + eps)  ->  Delta s^T C^+ Delta s   (eps -> 0),

since the u_M term has a zero numerator. The Fisher direction w = C_reg^-1 Delta s is also orthogonal
to 1 for every eps (C_reg^-1 keeps the eigenvectors of C). So the regularization does not change the
detector along the null direction; it only shrinks the small-eigenvalue directions, which is what
``d2_regularization_sweep`` measures.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import linalg, stats

from src.pes.covariance import class_means, pooled_covariance, regularization_epsilon


def mahalanobis_d2(delta: np.ndarray, C: np.ndarray) -> float:
    """delta^T C^-1 delta for a positive definite C."""
    return float(delta @ linalg.solve(C, delta, assume_a="pos"))


def mahalanobis_d2_pinv(delta: np.ndarray, C: np.ndarray, rtol: float = 1e-10) -> float:
    """delta^T C^+ delta, dropping the eigenvalues below rtol * lambda_max (the limit eps -> 0)."""
    eig, vec = np.linalg.eigh(np.asarray(C, dtype=float))
    keep = eig > rtol * eig.max()
    proj = vec[:, keep].T @ delta
    return float(np.sum(proj**2 / eig[keep]))


def d2_regularization_sweep(
    delta: np.ndarray, C: np.ndarray, alphas: Sequence[float], rtol: float = 1e-10
) -> pd.DataFrame:
    """d^2 for C + eps I over the relative regularizations ``alphas``, with the pseudo-inverse limit."""
    limit = mahalanobis_d2_pinv(delta, C, rtol)
    rows = []
    for alpha in alphas:
        eps = regularization_epsilon(C, alpha)
        d2 = mahalanobis_d2(delta, C + eps * np.eye(C.shape[0]))
        rows.append({"alpha": float(alpha), "epsilon": eps, "d2": d2, "d2_pinv": limit, "ratio_to_pinv": d2 / limit})
    return pd.DataFrame(rows)


@dataclass
class FisherDiscriminant:
    """T(x) = w^T x with w = C_reg^-1 (s1 - s0), C the pooled within-class covariance."""

    w: np.ndarray
    s1: np.ndarray
    s0: np.ndarray
    alpha: float
    epsilon: float
    d2: float

    @property
    def d(self) -> float:
        return float(np.sqrt(self.d2))

    @property
    def n_macs(self) -> int:
        return int(self.w.size)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.w


def fit_fisher(X: np.ndarray, y: np.ndarray, alpha: float = 1e-6, C: Optional[np.ndarray] = None) -> FisherDiscriminant:
    """Fisher discriminant on (X, y) with Tikhonov regularization alpha (relative to tr(C) / M)."""
    s1, s0 = class_means(X, y)
    C = pooled_covariance(X, y) if C is None else C
    eps = regularization_epsilon(C, alpha)
    C_reg = C + eps * np.eye(C.shape[0])
    delta = s1 - s0
    w = linalg.solve(C_reg, delta, assume_a="pos")
    return FisherDiscriminant(w=w, s1=s1, s0=s0, alpha=float(alpha), epsilon=eps, d2=float(delta @ w))


# ----------------------------------------------------------------------------- other detectors
@dataclass
class QuadraticDiscriminant:
    """Neyman-Pearson test for Gaussian classes with different covariances (QDA).

    T(x) = ln N(x; s1, C1) - ln N(x; s0, C0)
         = -1/2 (x - s1)^T C1^-1 (x - s1) + 1/2 (x - s0)^T C0^-1 (x - s0) - 1/2 ln(|C1| / |C0|),

    with each C_k Tikhonov-regularized. On the simplex both C_k have the null eigenvector 1 and
    (x - s_k)^T 1 = 0, so the regularized null direction only adds a constant to T (absorbed by the
    threshold).
    """

    s1: np.ndarray
    s0: np.ndarray
    P1: np.ndarray
    P0: np.ndarray
    log_det_ratio: float
    alpha: float

    @property
    def n_macs(self) -> int:
        """M^2 + 2M: A x (M^2), x^T (A x) (M) and b^T x (M) for T(x) = x^T A x + b^T x + c."""
        M = self.s1.size
        return int(M * M + 2 * M)

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        d1, d0 = X - self.s1, X - self.s0
        q1 = np.einsum("ij,jk,ik->i", d1, self.P1, d1)
        q0 = np.einsum("ij,jk,ik->i", d0, self.P0, d0)
        return -0.5 * q1 + 0.5 * q0 - 0.5 * self.log_det_ratio


def _regularized_inverse(C: np.ndarray, alpha: float):
    C_reg = C + regularization_epsilon(C, alpha) * np.eye(C.shape[0])
    eig, vec = np.linalg.eigh(C_reg)
    return (vec / eig) @ vec.T, float(np.sum(np.log(eig)))


def fit_qda(X: np.ndarray, y: np.ndarray, alpha: float = 1e-6) -> QuadraticDiscriminant:
    """QDA with each class covariance regularized by alpha (relative to its own tr(C) / M)."""
    from src.pes.covariance import class_covariances

    s1, s0 = class_means(X, y)
    C1, C0 = class_covariances(X, y)
    P1, logdet1 = _regularized_inverse(C1, alpha)
    P0, logdet0 = _regularized_inverse(C0, alpha)
    return QuadraticDiscriminant(s1=s1, s0=s0, P1=P1, P0=P0, log_det_ratio=logdet1 - logdet0, alpha=float(alpha))


@dataclass
class LogisticDetector:
    """Linear detector w^T x + b fitted by logistic regression (no Gaussian assumption)."""

    w: np.ndarray
    b: float

    @property
    def n_macs(self) -> int:
        return int(self.w.size)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.w + self.b


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float = 1e4, max_iter: int = 5000) -> LogisticDetector:
    """Logistic regression with a weak L2 penalty; the inputs are divided by one global scale for the
    solver (direction unchanged) and the weights are mapped back to the original units."""
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, dtype=float)
    scale = float(X.std()) or 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=C, max_iter=max_iter).fit(X / scale, np.asarray(y).ravel())
    return LogisticDetector(w=clf.coef_.ravel() / scale, b=float(clf.intercept_[0]))


# ----------------------------------------------------------------------------- detection theory
def q_function(x):
    """Q(x) = P(N(0, 1) > x)."""
    return stats.norm.sf(x)


def q_inverse(p):
    """Q^-1(p)."""
    return stats.norm.isf(p)


def theoretical_roc(d: float, pfa):
    """P_D = Q(Q^-1(P_FA) - d): ROC of the NP detector for Gaussian classes with a common covariance."""
    return q_function(q_inverse(np.asarray(pfa, dtype=float)) - d)


def equivalent_d(pd_, pfa, clip: float = 1e-9):
    """d_eq = Q^-1(P_FA) - Q^-1(P_D): the d of the Gaussian equal-covariance model through (P_FA, P_D).

    Constant along the ROC (= d) for that model; for any other detector it puts operating points of
    different detectors on one scale. Probabilities are clipped to [clip, 1 - clip].
    """
    pd_ = np.clip(np.asarray(pd_, dtype=float), clip, 1 - clip)
    pfa = np.clip(np.asarray(pfa, dtype=float), clip, 1 - clip)
    return q_inverse(pfa) - q_inverse(pd_)


def equivalent_d_curve(pd_, pfa, n1: int, n0: int, min_count: int = 5) -> np.ndarray:
    """d_eq along an empirical ROC, NaN where a tail has fewer than ``min_count`` events.

    With n1 signal and n0 background events, P_D = 1 or P_FA = 0 (or a handful of events) make
    Q^-1 diverge or depend on single events; those points are not estimable and are masked.
    """
    pd_ = np.asarray(pd_, dtype=float)
    pfa = np.asarray(pfa, dtype=float)
    out = equivalent_d(pd_, pfa)
    unreliable = ((1.0 - pd_) * n1 < min_count) | (pfa * n0 < min_count)
    return np.where(unreliable, np.nan, out)


@dataclass
class BinormalFit:
    """T | H_k ~ N(mu_k, sigma_k^2): the ROC is P_D = Q((sigma0 Q^-1(P_FA) - (mu1 - mu0)) / sigma1).

    On normal-deviate axes the ROC is a line of slope sigma0 / sigma1; equal variances give slope 1
    and d_eq = (mu1 - mu0) / sigma at every operating point.
    """

    mu1: float
    mu0: float
    sigma1: float
    sigma0: float

    @property
    def slope(self) -> float:
        return self.sigma0 / self.sigma1

    @property
    def d_a(self) -> float:
        """Separation in units of the RMS standard deviation, (mu1 - mu0) / sqrt((s1^2 + s0^2) / 2)."""
        return (self.mu1 - self.mu0) / np.sqrt(0.5 * (self.sigma1**2 + self.sigma0**2))

    def roc(self, pfa):
        return q_function((self.sigma0 * q_inverse(np.asarray(pfa, dtype=float)) - (self.mu1 - self.mu0)) / self.sigma1)

    def equivalent_d(self, pfa):
        """Closed form Q^-1(P_FA) (1 - sigma0 / sigma1) + (mu1 - mu0) / sigma1 (no clipping of P_D near 1)."""
        z = q_inverse(np.asarray(pfa, dtype=float))
        return z * (1.0 - self.slope) + (self.mu1 - self.mu0) / self.sigma1


def fit_binormal(y: np.ndarray, scores: np.ndarray) -> BinormalFit:
    """Binormal model from the class means and standard deviations (ddof = 1) of the scores."""
    y = np.asarray(y).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    e, j = s[y == 1], s[y == 0]
    return BinormalFit(float(e.mean()), float(j.mean()), float(e.std(ddof=1)), float(j.std(ddof=1)))
