"""Fisher linear discriminant and Mahalanobis distance with a regularized covariance.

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
from scipy import linalg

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
