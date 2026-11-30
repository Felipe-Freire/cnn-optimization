"""PES detection: Gaussian detection theory, QDA/logistic detectors, working points and the holdout protocol."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score

from pes_synthetic import gaussian_two_class, simplex_two_class
from src.pes import benchmark as bm
from src.pes import detection as det
from src.pes import plots
from src.pes.artifacts import load_optimization_artifacts
from src.pes.sp import roc_at_pfa, sp_at_threshold, threshold_at_pd


# ----------------------------------------------------------------------------- theory
def test_equivalent_d_is_constant_on_the_gaussian_roc():
    pfa = np.logspace(-4, -0.5, 30)
    pd_ = det.theoretical_roc(1.7, pfa)
    np.testing.assert_allclose(det.equivalent_d(pd_, pfa), 1.7, atol=1e-9)
    assert det.theoretical_roc(0.0, 0.1) == pytest.approx(0.1)


def test_binormal_reduces_to_the_gaussian_roc_with_equal_variances():
    fit = det.BinormalFit(mu1=2.0, mu0=0.0, sigma1=1.0, sigma0=1.0)
    pfa = np.array([1e-3, 1e-2, 0.1])
    np.testing.assert_allclose(fit.roc(pfa), det.theoretical_roc(2.0, pfa))
    assert fit.slope == 1.0 and fit.d_a == pytest.approx(2.0)
    wide = det.BinormalFit(mu1=2.0, mu0=0.0, sigma1=1.0, sigma0=2.0)
    deq = wide.equivalent_d(pfa)
    zfa = stats.norm.isf(pfa)
    np.testing.assert_allclose(deq, zfa * (1 - 2.0) + 2.0)  # linear in Q^-1(P_FA) with slope 1 - sigma0/sigma1


def test_fisher_holdout_roc_matches_theory_on_gaussian_data():
    X, y, _, _ = gaussian_two_class(n_per_class=30000, d=1.5, seed=3)
    idx = np.random.default_rng(3).permutation(len(y))
    X, y = X[idx], y[idx]
    fd = det.fit_fisher(X[:40000], y[:40000], alpha=0.0)
    pfa = np.array([0.02, 0.05, 0.1, 0.2])
    emp = roc_at_pfa(y[40000:], fd.scores(X[40000:]), pfa)
    np.testing.assert_allclose(emp, det.theoretical_roc(1.5, pfa), atol=0.03)  # ~3 sigma binomial at 1e4 events per class
    b = det.fit_binormal(y[40000:], fd.scores(X[40000:]))
    assert b.slope == pytest.approx(1.0, abs=0.03)


# ----------------------------------------------------------------------------- detectors
def test_qda_is_the_gaussian_log_likelihood_ratio():
    rng = np.random.default_rng(4)
    C1, C0 = np.diag([1.0, 0.5, 2.0]), np.array([[2.0, 0.3, 0.0], [0.3, 1.0, 0.2], [0.0, 0.2, 1.5]])
    X = np.vstack([rng.multivariate_normal([1, 0, 0], C1, 20000), rng.multivariate_normal([0, 0, 0.5], C0, 20000)])
    y = np.r_[np.ones(20000), np.zeros(20000)]
    q = det.fit_qda(X, y, alpha=0.0)
    s1, s0 = X[y == 1].mean(0), X[y == 0].mean(0)
    ref = stats.multivariate_normal(s1, np.cov(X[y == 1].T)).logpdf(X[:50]) - stats.multivariate_normal(s0, np.cov(X[y == 0].T)).logpdf(X[:50])
    np.testing.assert_allclose(q.scores(X[:50]), ref, rtol=1e-8, atol=1e-8)
    assert roc_auc_score(y, q.scores(X)) > roc_auc_score(y, det.fit_fisher(X, y, 0.0).scores(X))
    assert q.n_macs == 3 * 3 + 2 * 3


def test_qda_and_logistic_on_the_simplex():
    X, y = simplex_two_class(n_per_class=3000, m=10)
    q = det.fit_qda(X, y, alpha=1e-4)
    assert np.all(np.isfinite(q.scores(X)))
    lg = det.fit_logistic(X, y)
    assert lg.n_macs == 10 and roc_auc_score(y, lg.scores(X)) > 0.9


# ----------------------------------------------------------------------------- operating points
def test_threshold_at_pd_is_the_highest_threshold_reaching_the_target():
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(4000), np.zeros(4000)]
    s = rng.normal(size=8000) + 2 * y
    for target in (0.96, 0.975, 0.985):
        t = threshold_at_pd(y, s, target)
        assert np.mean(s[y == 1] >= t) >= target
        higher = np.min(s[(y == 1) & (s > t)])
        assert np.mean(s[y == 1] >= higher) < target


def test_roc_at_pfa_staircase():
    y = np.r_[np.ones(1000), np.zeros(1000)]
    s = np.r_[np.arange(1000.0), np.arange(1000.0) - 300]
    np.testing.assert_allclose(roc_at_pfa(y, s, [0.0, 0.3, 0.5]), [0.3, 0.6, 0.8])


# ----------------------------------------------------------------------------- protocol
def _toy_protocol():
    X, y, _, _ = gaussian_two_class(n_per_class=6000, m=4, d=2.0, seed=6)
    idx = np.random.default_rng(6).permutation(len(y))
    X, y = X[idx], y[idx]
    X_dev, y_dev, X_ho, y_ho = X[:9600], y[:9600], X[9600:], y[9600:]
    folds = [(np.arange(0, 7680), np.arange(7680, 9600)), (np.arange(1920, 9600), np.arange(0, 1920))]
    detectors = {"Fisher": (X_dev, X_ho, lambda a, b: det.fit_fisher(a, b, 0.0)),
                 "Logística": (X_dev, X_ho, det.fit_logistic)}
    return bm.evaluate_on_holdout(detectors, y_dev, y_ho, folds), y_ho


def test_evaluate_on_holdout_uses_validation_thresholds():
    ev, y_ho = _toy_protocol()
    assert len(ev.knee) == 4 and len(ev.working_points) == 4 * 3
    row = ev.knee.iloc[0]
    s_ho = ev.holdout_scores["Fisher"][0]
    assert (row.sp_holdout, row.pd_holdout, row.fa_holdout) == pytest.approx(sp_at_threshold(y_ho, s_ho, row.threshold))
    assert (ev.working_points["pd_val"] >= ev.working_points["pd_target"]).all()
    assert ev.knee["d_eq_holdout"].between(1.6, 2.4).all()
    summary = ev.summary()
    assert set(summary["detector"]) == {"Fisher", "Logística"} and "sp_holdout_mean" in summary
    m, s = ev.mean_roc("Fisher", y_ho, np.array([0.01, 0.1]))
    assert m.shape == (2,) and np.all(s >= 0)
    diff = bm.paired_against(ev.knee, "Fisher")
    assert list(diff["detector"]) == ["Logística"] and diff["n"].iloc[0] == 2


def test_cnn_reference_from_the_committed_run():
    art = load_optimization_artifacts(version=2)
    ref = bm.cnn_holdout_reference(art.paired_cv, art.cv_results, art.cnn_macs, art.allocation_label)
    assert len(ref) == 15 and (ref["n_macs"] == 1376).all()
    kkt = ref[ref["detector"] == "CNN1D KKT 5-3-6"]
    np.testing.assert_allclose(kkt["sp_holdout"], art.paired_cv["sp_holdout_kkt"])
    assert np.isfinite(kkt["d_eq_holdout"]).all()
    assert ref[ref["detector"] == "CNN1D FP32"]["d_eq_holdout"].isna().all()


def test_detection_figures(tmp_path):
    ev, y_ho = _toy_protocol()
    grid = np.logspace(-3, -0.5, 40)
    curves = {name: ev.mean_roc(name, y_ho, grid) for name in ["Fisher", "Logística"]}
    deq = {name: det.equivalent_d(curves[name][0], grid) for name in curves}
    pts = {"A": {"CNN": ([0.03], [0.98])}}
    plots.plot_roc_theory({"A": curves}, grid, {"A": 2.0}, pts, "roc", save_path=str(tmp_path / "roc.png"))
    b = det.fit_binormal(y_ho, ev.holdout_scores["Fisher"][0])
    plots.plot_equivalent_d_curves({"A": deq}, grid, {"A": 2.0}, {"A": b.equivalent_d(grid)},
                                   {"A": {"CNN": ([0.03], [2.0])}}, "deq", save_path=str(tmp_path / "deq.png"))
    plots.plot_statistic_distributions({"A": (y_ho, ev.holdout_scores["Fisher"][0], b)}, "dist",
                                       save_path=str(tmp_path / "dist.png"))
    summary = ev.summary()
    summary["family"] = ["Linear", "Linear"]
    plots.plot_detector_comparison(summary, "cmp", save_path=str(tmp_path / "cmp.png"))
    for name in ["roc", "deq", "dist", "cmp"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000


def test_equivalent_d_curve_masks_unestimable_tails():
    pfa = np.array([1e-5, 0.01, 0.1, 0.5])
    pd_ = np.array([0.5, 0.9, 0.99, 1.0])
    deq = det.equivalent_d_curve(pd_, pfa, n1=1000, n0=1000)
    assert np.isnan(deq[0]) and np.isnan(deq[-1])  # 0.01 jets accepted; no electron lost
    np.testing.assert_allclose(deq[1:3], det.equivalent_d(pd_[1:3], pfa[1:3]))


def test_operating_thresholds_per_fold():
    ev, y_ho = _toy_protocol()
    X, y, _, _ = gaussian_two_class(n_per_class=6000, m=4, d=2.0, seed=6)
    idx = np.random.default_rng(6).permutation(len(y))
    y_dev = y[idx][:9600]
    folds = [(np.arange(0, 7680), np.arange(7680, 9600)), (np.arange(1920, 9600), np.arange(0, 1920))]
    X_dev = X[idx][:9600]
    val = [m.scores(X_dev[va]) for m, (_, va) in zip(ev.models["Fisher"], folds)]
    thr = bm.operating_thresholds(y_dev, folds, val)
    assert set(thr[0]) == {"Joelho", "Tight", "Medium", "Loose"}
    knee = ev.knee[ev.knee["detector"] == "Fisher"]["threshold"].to_numpy()
    np.testing.assert_allclose([t["Joelho"] for t in thr], knee)
    wp = ev.working_points[(ev.working_points["detector"] == "Fisher") & (ev.working_points["working_point"] == "Tight")]
    np.testing.assert_allclose([t["Tight"] for t in thr], wp["threshold"].to_numpy())
