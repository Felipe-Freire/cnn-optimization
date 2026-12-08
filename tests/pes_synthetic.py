"""Synthetic data with known answers for the PES tests (imported by tests/test_pes_*.py)."""

import numpy as np


def simplex_two_class(n_per_class: int = 4000, m: int = 12, seed: int = 0):
    """Two classes of L1-normalized 'rings' (Dirichlet rows, each summing to 1).

    Electrons concentrate the energy in the first rings; jets spread it. Returns (X, y) with the
    electrons first, as in the Ringer data.
    """
    rng = np.random.default_rng(seed)
    base = np.linspace(3.0, 0.5, m)
    alpha_e = base * np.r_[np.full(m // 3, 4.0), np.ones(m - m // 3)]
    alpha_j = base[::-1] + 1.0
    X = np.vstack([rng.dirichlet(alpha_e, n_per_class), rng.dirichlet(alpha_j, n_per_class)])
    y = np.r_[np.ones(n_per_class), np.zeros(n_per_class)]
    return X, y


def gaussian_two_class(n_per_class: int = 20000, m: int = 6, d: float = 1.5, seed: int = 0):
    """x = s_i + n, n ~ N(0, C) shared by both classes, with (s1 - s0)^T C^-1 (s1 - s0) = d^2."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, m))
    C = A @ A.T + m * np.eye(m)
    direction = rng.normal(size=m)
    delta = direction * d / np.sqrt(direction @ np.linalg.solve(C, direction))
    L = np.linalg.cholesky(C)
    noise = rng.normal(size=(2 * n_per_class, m)) @ L.T
    X = noise + np.r_[np.tile(delta, (n_per_class, 1)), np.zeros((n_per_class, m))]
    y = np.r_[np.ones(n_per_class), np.zeros(n_per_class)]
    return X, y, C, delta


def hidden_low_variance_direction(n_per_class: int = 5000, seed: int = 0):
    """Classes separated along a low-variance axis, with a high-variance axis carrying no label
    information: PCA ranks the useless axis first, PCD the useful one."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_class
    y = np.r_[np.ones(n_per_class), np.zeros(n_per_class)]
    loud = rng.normal(scale=10.0, size=n)
    quiet = rng.normal(scale=0.5, size=n) + 1.0 * y
    other = rng.normal(scale=2.0, size=(n, 3))
    return np.column_stack([loud, quiet, other]), y
