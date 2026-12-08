"""Covariance of the normalized rings, Tikhonov regularization and conditioning diagnostics.

With the L1 normalization every event satisfies 1^T x = 1, so 1^T (x - mu) = 0 and the sample
covariance of each class (and the pooled one) has C 1 = 0 exactly: rank M - 1, det(C) = 0, not
just ill-conditioned. Tikhonov regularization, C_reg = C + eps I, makes it invertible. Because both
class means also sum to 1, Delta s = s1 - s0 is orthogonal to 1, i.e. it lies in the range of C;
see ``src.pes.detection`` for the consequence on d^2 and on the Fisher direction.
"""

from typing import Dict, Tuple

import numpy as np


def class_means(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(s1, s0): mean ring vector of electrons (y = 1) and jets (y = 0)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    return X[y == 1].mean(axis=0), X[y == 0].mean(axis=0)


def class_covariances(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(C1, C0): sample covariances (ddof = 1) of electrons and jets."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    return sample_covariance(X[y == 1]), sample_covariance(X[y == 0])


def sample_covariance(X: np.ndarray) -> np.ndarray:
    """Sample covariance (ddof = 1) of the columns of X, always 2-D (also for a single column)."""
    return np.atleast_2d(np.cov(np.asarray(X, dtype=float), rowvar=False))


def null_space(C: np.ndarray, rtol: float = 1e-12) -> np.ndarray:
    """Orthonormal basis (columns) of the eigenvectors of C with eigenvalue <= rtol * lambda_max.

    For rings on the simplex it is the single direction 1 / sqrt(M).
    """
    eig, vec = np.linalg.eigh(np.asarray(C, dtype=float))
    return vec[:, eig <= rtol * max(eig.max(), 0.0)]


def pooled_covariance(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Within-class covariance ((n1 - 1) C1 + (n0 - 1) C0) / (n1 + n0 - 2), the common C of the model."""
    y = np.asarray(y).ravel()
    n1, n0 = int(np.sum(y == 1)), int(np.sum(y == 0))
    C1, C0 = class_covariances(X, y)
    return ((n1 - 1) * C1 + (n0 - 1) * C0) / (n1 + n0 - 2)


def regularization_epsilon(C: np.ndarray, alpha: float) -> float:
    """eps = alpha * tr(C) / M: alpha is relative to the mean eigenvalue, so it does not depend on scale."""
    return float(alpha * np.trace(C) / C.shape[0])


def tikhonov(C: np.ndarray, alpha: float) -> np.ndarray:
    """C_reg = C + eps I with eps = alpha * tr(C) / M."""
    return C + regularization_epsilon(C, alpha) * np.eye(C.shape[0])


def conditioning_report(C: np.ndarray, rank_rtol: float = 1e-10) -> Dict[str, object]:
    """Eigenvalues (descending), condition number, numerical rank and the residual of C 1 = 0.

    ``ones_residual`` = ||C 1|| / (||C||_2 ||1||): ~1e-16 for rows on the simplex (1 is an exact
    null vector), O(1) otherwise. ``logdet`` is log det(C) (``-inf`` when singular).
    """
    C = np.asarray(C, dtype=float)
    eig = np.sort(np.linalg.eigvalsh(C))[::-1]
    lam_max = float(eig[0])
    lam_min = float(eig[-1])
    ones = np.ones(C.shape[0])
    sign, logdet = np.linalg.slogdet(C)
    return {
        "eigenvalues": eig,
        "lambda_max": lam_max,
        "lambda_min": lam_min,
        "condition_number": float(lam_max / lam_min) if lam_min > 0 else np.inf,
        "numerical_rank": int(np.sum(eig > rank_rtol * lam_max)),
        "dimension": int(C.shape[0]),
        "ones_residual": float(np.linalg.norm(C @ ones) / (lam_max * np.linalg.norm(ones))),
        "logdet": float(logdet) if sign > 0 else -np.inf,
    }
