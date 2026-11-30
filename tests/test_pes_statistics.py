"""PES: moments and parametric fits, covariance on the simplex, Fisher/Mahalanobis, PCA and PCD."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression

from pes_synthetic import gaussian_two_class, hidden_low_variance_direction, simplex_two_class
from src.pes import covariance as cov
from src.pes import descriptive as desc
from src.pes import detection as det
from src.pes import reduction as red


# ----------------------------------------------------------------------------- descriptive
def test_gamma_estimators_recover_parameters():
    x = np.random.default_rng(0).gamma(2.5, 0.01, size=60000)
    for k, theta in (desc.gamma_moments(x), desc.gamma_mle(x)):
        assert k == pytest.approx(2.5, rel=0.03) and theta == pytest.approx(0.01, rel=0.03)


def test_beta_estimators_recover_parameters():
    x = np.random.default_rng(1).beta(2.0, 30.0, size=60000)
    for a, b in (desc.beta_moments(x), desc.beta_mle(x)):
        assert a == pytest.approx(2.0, rel=0.04) and b == pytest.approx(30.0, rel=0.04)


def test_hurdle_fit_mass_at_zero_and_family_choice():
    rng = np.random.default_rng(2)
    n = 40000
    gamma_ring = np.where(rng.random(n) < 0.3, 0.0, rng.gamma(2.0, 0.02, size=n))
    out = desc.fit_ring_distribution(gamma_ring)
    assert out["pi0"] == pytest.approx(0.3, abs=0.01) and out["frac_negative"] == 0
    assert out["gamma_k_mle"] == pytest.approx(2.0, rel=0.05)
    assert out["best_family"] == "gamma"
    beta_ring = rng.beta(0.8, 6.0, size=n)
    assert desc.fit_ring_distribution(beta_ring)["best_family"] == "beta"
    empty = desc.fit_ring_distribution(np.zeros(100))
    assert empty["pi0"] == 1.0 and empty["best_family"] == "n/a"


def test_ring_moments_and_census():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.gamma(2, 1, 1000), np.zeros(1000), rng.normal(size=1000)])
    y = np.r_[np.ones(500), np.zeros(500)]
    m = desc.ring_moments(X, y, layers=["A", "B", "C"])
    e0 = m[(m["class"] == "electron") & (m["ring"] == 0)].iloc[0]
    assert e0["skewness"] == pytest.approx(stats.skew(X[:500, 0], bias=False))
    assert e0["excess_kurtosis"] == pytest.approx(stats.kurtosis(X[:500, 0], bias=False))
    assert np.isnan(m[m["ring"] == 1]["skewness"]).all() and (m[m["ring"] == 1]["frac_zero"] == 1).all()
    assert m[m["ring"] == 2]["frac_negative"].between(0.4, 0.6).all()

    Xs = np.vstack([np.full((3, 4), 0.25), np.zeros((1, 4)), -np.full((1, 4), 0.25)])
    census = desc.event_sum_census(Xs)
    assert census["frac_sum_one"] == pytest.approx(0.6)
    assert census["frac_sum_zero"] == pytest.approx(0.2) and census["frac_sum_minus_one"] == pytest.approx(0.2)


def test_correlation_and_discrimination():
    X, y = hidden_low_variance_direction()
    X = np.column_stack([X, np.ones(len(y))])
    R = desc.correlation_matrix(X)
    np.testing.assert_allclose(np.diag(R)[:-1], 1.0)
    assert np.isnan(R[-1]).all()
    d = desc.ring_discrimination(X, y)
    assert d.loc[1, "rank_gini"] == 1 and d.loc[1, "auc"] > 0.8
    assert d.loc[0, "gini"] < 0.05 and d.loc[5, "gini"] == 0


# ----------------------------------------------------------------------------- covariance
def test_simplex_covariance_is_exactly_singular_along_ones():
    X, y = simplex_two_class()
    C = cov.pooled_covariance(X, y)
    rep = cov.conditioning_report(C)
    assert rep["numerical_rank"] == X.shape[1] - 1
    assert rep["ones_residual"] < 1e-12
    assert rep["condition_number"] > 1e12
    C_reg = cov.tikhonov(C, 1e-4)
    assert cov.conditioning_report(C_reg)["numerical_rank"] == X.shape[1]
    assert cov.regularization_epsilon(C, 1e-4) == pytest.approx(1e-4 * np.trace(C) / X.shape[1])


def test_pooled_covariance_formula():
    X, y = simplex_two_class(n_per_class=300, m=5)
    C1, C0 = cov.class_covariances(X, y)
    np.testing.assert_allclose(cov.pooled_covariance(X, y), (299 * C1 + 299 * C0) / 598)


# ----------------------------------------------------------------------------- detection
def test_mean_difference_is_orthogonal_to_ones_and_d2_converges():
    X, y = simplex_two_class()
    s1, s0 = cov.class_means(X, y)
    delta = s1 - s0
    assert abs(delta.sum()) < 1e-12
    C = cov.pooled_covariance(X, y)
    sweep = det.d2_regularization_sweep(delta, C, [1e-1, 1e-3, 1e-6, 1e-9])
    assert sweep["d2"].is_monotonic_increasing  # eps shrinks -> d^2 grows to the limit
    assert sweep["ratio_to_pinv"].iloc[-1] == pytest.approx(1.0, rel=1e-5)
    for alpha in (1e-2, 1e-6):
        w = det.fit_fisher(X, y, alpha).w
        assert abs(w.sum()) / np.linalg.norm(w) < 1e-8  # Fisher direction orthogonal to 1


def test_fisher_recovers_gaussian_detectability():
    X, y, C, delta = gaussian_two_class(d=1.5)
    fd = det.fit_fisher(X, y, alpha=0.0)
    assert fd.d == pytest.approx(1.5, rel=0.03)
    w_true = np.linalg.solve(C, delta)
    assert abs(fd.w @ w_true) / (np.linalg.norm(fd.w) * np.linalg.norm(w_true)) > 0.999
    assert det.mahalanobis_d2_pinv(delta, C) == pytest.approx(det.mahalanobis_d2(delta, C))
    assert fd.n_macs == X.shape[1]


# ----------------------------------------------------------------------------- reduction
def test_pca_matches_eigendecomposition():
    X, y = simplex_two_class(m=8)
    p = red.fit_pca(X)
    np.testing.assert_allclose(p.components @ p.components.T, np.eye(8), atol=1e-10)
    assert np.all(np.diff(p.score) <= 1e-15)
    eig = np.clip(np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1], 0, None)
    np.testing.assert_allclose(p.score, eig, rtol=1e-10, atol=1e-15)
    assert p.score[-1] < 1e-14 * p.score[0]  # the direction 1 has no variance


def test_foley_sammon_pcd_properties():
    X, y = simplex_two_class(m=10)
    alpha = 1e-6
    p = red.fit_pcd_fisher(X, y, alpha=alpha)
    W = p.components
    assert p.n_components == 9  # at most M - 1 on the simplex
    np.testing.assert_allclose(W @ W.T, np.eye(9), atol=1e-8)
    assert np.max(np.abs(W.sum(axis=1))) < 1e-6  # all orthogonal to 1
    assert np.all(np.diff(p.score) <= 1e-12 * p.score[0])  # nested maximizations: J non-increasing
    w_fisher = det.fit_fisher(X, y, alpha).w
    assert abs(W[0] @ w_fisher) / np.linalg.norm(w_fisher) == pytest.approx(1.0, abs=1e-9)

    # Second direction = max of J over the orthogonal complement of the first (brute force)
    s1, s0 = cov.class_means(X, y)
    delta = s1 - s0
    Sw = cov.tikhonov(cov.pooled_covariance(X, y), alpha)
    Q = np.linalg.svd(np.eye(10) - np.outer(W[0], W[0]))[0][:, :9]
    q = np.linalg.solve(Q.T @ Sw @ Q, Q.T @ delta)
    w2 = Q @ q
    assert abs(W[1] @ w2) / np.linalg.norm(w2) == pytest.approx(1.0, abs=1e-6)


def test_logistic_pcd_is_orthonormal_and_starts_at_logistic_direction():
    X, y = simplex_two_class(m=8, n_per_class=2000)
    p = red.fit_pcd_logistic(X, y, n_components=4)
    np.testing.assert_allclose(p.components @ p.components.T, np.eye(p.n_components), atol=1e-8)
    assert np.max(np.abs(p.components.sum(axis=1))) < 1e-4
    Xc = X - X.mean(axis=0)
    coef = LogisticRegression(C=1e4, max_iter=5000).fit(Xc / Xc.std(), y).coef_.ravel()
    assert abs(p.components[0] @ coef) / np.linalg.norm(coef) == pytest.approx(1.0, abs=1e-6)


def test_pcd_beats_pca_when_the_discriminant_axis_is_quiet():
    X, y = hidden_low_variance_direction()
    idx = np.random.default_rng(0).permutation(len(y))
    X, y = X[idx], y[idx]
    folds = [(np.arange(0, 8000), np.arange(8000, 10000))]
    fitters = {"PCA": red.fit_pca, "PCD (Fisher)": red.fit_pcd_fisher}
    df = red.cross_validated_reduction(X, y, fitters, ks=[1, 2, 5], folds=folds)
    auc = df.set_index(["method", "k"])["auc_eval"]
    assert auc[("PCD (Fisher)", 1)] > 0.8 > auc[("PCA", 1)]
    assert auc[("PCA", 5)] == pytest.approx(auc[("PCD (Fisher)", 5)], abs=1e-6)  # full space: same detector
    summary = red.summarize_folds(df, ["method", "k"])
    assert {"sp_eval_mean", "sp_eval_std"} <= set(summary.columns)


def test_evaluate_representations_with_and_without_projection():
    X, y = simplex_two_class(m=8, n_per_class=1500)
    idx = np.random.default_rng(1).permutation(len(y))
    X, y = X[idx], y[idx]
    folds = [(np.arange(0, 2400), np.arange(2400, 3000)), (np.arange(600, 3000), np.arange(0, 600))]
    reps = {"bruto": (X, None, None), "PCD-3": (X, red.fit_pcd_fisher, 3)}
    df = red.evaluate_representations(reps, y, folds)
    assert len(df) == 4 and set(df["n_features"]) == {8, 3} and set(df["classifier"]) == {"Fisher"}
    assert df["sp_eval"].between(0.5, 1.0).all()
    both = red.evaluate_representations(reps, y, folds, classifiers=("Fisher", "Logística"))
    assert len(both) == 8 and both[both["classifier"] == "Logística"]["d2_train"].isna().all()


def test_logistic_matches_fisher_on_gaussian_equal_covariance():
    # Under the Fisher model both are consistent estimators of the same (NP-optimal) direction
    X, y, _, _ = gaussian_two_class(n_per_class=15000, d=1.2)
    idx = np.random.default_rng(2).permutation(len(y))
    X, y = X[idx], y[idx]
    tr, va = np.arange(0, 24000), np.arange(24000, 30000)
    fisher = red.evaluate_linear(X[tr], y[tr], X[va], y[va], alpha=0.0)
    logistic = red.evaluate_logistic(X[tr], y[tr], X[va], y[va])
    assert logistic["auc_eval"] == pytest.approx(fisher["auc_eval"], abs=2e-3)
    assert fisher["d2_eval"] == pytest.approx(1.44, rel=0.08)
