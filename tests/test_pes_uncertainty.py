"""PES uncertainty and paired tests: CRLB, delta method, Beta posteriors, McNemar/Holm/equivalence and the CNN score cache."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.pes import hypothesis as hyp
from src.pes import uncertainty as unc
from src.pes.predictions import CNNPredictions, load_or_reproduce, prediction_config, reproduction_check
from src.pes.sp import sp_at_threshold, sp_index, sp_knee


# ----------------------------------------------------------------------------- uncertainty
def test_crlb_of_the_proposal_and_its_attainment():
    # sigma of P_D^ at P_D = 97.5 % with the N1 = 7713 holdout electrons: 0.18 p.p.
    assert unc.binomial_std(0.975, 7713) == pytest.approx(0.001778, abs=1e-6)
    k = np.random.default_rng(0).binomial(7713, 0.975, 200_000) / 7713
    assert k.var() == pytest.approx(0.975 * 0.025 / 7713, rel=0.02)  # MLE k/n attains the bound


def test_sp_gradient_matches_finite_differences():
    pd_, fa, h = 0.988, 0.034, 1e-7
    g_pd, g_fa = unc.sp_gradient(pd_, fa)
    assert g_pd == pytest.approx((sp_index(pd_ + h, fa) - sp_index(pd_ - h, fa)) / (2 * h), rel=1e-6)
    assert g_fa == pytest.approx((sp_index(pd_, fa + h) - sp_index(pd_, fa - h)) / (2 * h), rel=1e-6)


def test_delta_method_matches_monte_carlo_and_posterior():
    pd_, fa, n1, n0 = 0.988, 0.034, 7713, 7713
    rng = np.random.default_rng(1)
    mc = sp_index(rng.binomial(n1, pd_, 200_000) / n1, rng.binomial(n0, fa, 200_000) / n0)
    delta = unc.sp_delta_std(pd_, fa, n1, n0)
    assert delta == pytest.approx(mc.std(), rel=0.03)
    post = unc.sp_posterior_samples(round(pd_ * n1), n1, round(fa * n0), n0, 100_000, rng)
    assert post.std() == pytest.approx(delta, rel=0.05)


def test_jeffreys_interval_edges_and_tail_coverage():
    assert unc.jeffreys_interval(0, 100)[0] == 0.0 and unc.jeffreys_interval(100, 100)[1] == 1.0
    # Exact coverage in the ROC tail (n p = 2.4 .. 40): binomial coverage oscillates with p, but Jeffreys
    # stays close to 95 % on average and never collapses, unlike the Wald (normal) interval.
    n, ps = 800, np.linspace(0.003, 0.05, 60)
    k = np.arange(n + 1)

    def coverage(interval):
        bounds = np.array([interval(int(kk), n) for kk in k])
        return np.array([np.sum(stats.binom.pmf(k, n, p) * ((bounds[:, 0] <= p) & (p <= bounds[:, 1]))) for p in ps])

    jeff, wald = coverage(unc.jeffreys_interval), coverage(unc.wald_interval)
    assert jeff.mean() == pytest.approx(0.95, abs=0.01) and jeff.min() > 0.9
    assert wald.min() < 0.85 and jeff.mean() > wald.mean()


def test_metric_uncertainty_is_consistent():
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(5000), np.zeros(5000)]
    s = rng.normal(size=10000) + 3 * y
    out = unc.metric_uncertainty(y, s, 1.2, n_samples=20000)
    sp, pd_, fa = sp_at_threshold(y, s, 1.2)
    assert (out["sp"], out["pd"], out["fa"]) == pytest.approx((sp, pd_, fa))
    for kind in ("delta", "bayes", "boot"):
        assert out[f"sp_ci_{kind}_low"] < sp < out[f"sp_ci_{kind}_high"]
    assert out["sp_std_boot"] == pytest.approx(out["sp_std_delta"], rel=0.05)


def test_fold_variance_components():
    comp = unc.fold_variance_components([0.97, 0.98, 0.975], [0.001, 0.001, 0.001])
    assert comp["sigma_folds"] == pytest.approx(0.005)
    assert comp["se_mean"] == pytest.approx(np.sqrt(0.001**2 + 0.005**2 / 3))


# ----------------------------------------------------------------------------- hypothesis tests
def test_mcnemar_textbook_counts():
    a = np.r_[np.ones(10), np.zeros(2), np.ones(50), np.zeros(38)].astype(bool)
    b = np.r_[np.zeros(10), np.ones(2), np.ones(50), np.zeros(38)].astype(bool)
    t = hyp.mcnemar_test(a, b)
    assert (t["b"], t["c"]) == (10, 2)
    assert t["p_exact"] == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert t["chi2"] == pytest.approx(49 / 12) and t["p_chi2"] == pytest.approx(stats.chi2.sf(49 / 12, 1))
    assert hyp.mcnemar_test(a, a)["p_exact"] == 1.0


def test_holm_adjustment():
    np.testing.assert_allclose(hyp.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_margins_and_equivalence():
    m = hyp.equivalence_margins(0.975, 0.03, 0.001)
    g_pd, g_fa = unc.sp_gradient(0.975, 0.03)
    assert m["jet"] == pytest.approx(0.001 / abs(g_fa)) and 0.0015 < m["jet"] < 0.0025
    rng = np.random.default_rng(4)
    y = np.r_[np.ones(8000), np.zeros(8000)]
    s = rng.normal(size=16000) + 3 * y
    same = hyp.compare_decisions(y, s, 1.0, s + 1e-9, 1.0, margins=m)
    assert same["equivalent"].all() and (same["p_exact"] == 1.0).all()
    shifted = hyp.compare_decisions(y, s, 1.0, s, 1.4, margins=m)  # B stricter: accepts fewer events
    jet = shifted.set_index("class").loc["jet"]
    assert jet["p_exact"] < 1e-6 and not jet["equivalent"] and jet["diff"] > 0
    assert jet["diff_ci_low"] < jet["diff"] < jet["diff_ci_high"]


# ----------------------------------------------------------------------------- CNN score cache
def _fake_predictions(rng):
    val = {k: [rng.random(40) for _ in range(2)] for k in ("fp32", "u8", "kkt")}
    ho = {k: [rng.random(30) for _ in range(2)] for k in ("fp32", "u8", "kkt")}
    return CNNPredictions(val, ho, {"a": 1})


def test_predictions_cache_roundtrip_and_hit(tmp_path):
    rng = np.random.default_rng(5)
    pred = _fake_predictions(rng)
    X_dev, X_ho = rng.random((80, 3)), rng.random((30, 3))
    cfg = prediction_config(X_dev, X_ho, {"conv1d_1": 5}, {"conv1d_1": 8}, 8, 3e-4, 1.2, 25, 42, 2)
    pred.config = cfg
    path = str(tmp_path / "pred.npz")
    pred.save(path)
    loaded, cached = load_or_reproduce(path, cfg, reproduce_kwargs={"not": "called"})  # would fail if retrained
    assert cached and loaded.n_folds == 2
    np.testing.assert_array_equal(loaded.holdout_scores["kkt"][1], pred.holdout_scores["kkt"][1])


def test_reproduction_check_reports_zero_for_identical_scores():
    rng = np.random.default_rng(6)
    pred = _fake_predictions(rng)
    y_dev = np.tile([1, 0], 40)
    y_ho = np.tile([1, 0], 15)
    folds = [(np.arange(0, 40), np.arange(40, 80)), (np.arange(40, 80), np.arange(0, 40))]
    rows = []
    for k, (_, va) in enumerate(folds, start=1):
        row = {"fold": k}
        for key in ("fp32", "u8", "kkt"):
            sp, _, _, thr = sp_knee(y_dev[va], pred.val_scores[key][k - 1])
            row[f"sp_val_{key}"] = sp
            row[f"sp_holdout_{key}"] = sp_at_threshold(y_ho, pred.holdout_scores[key][k - 1], thr)[0]
        rows.append(row)
    chk = reproduction_check(pred, y_dev, y_ho, folds, pd.DataFrame(rows))
    assert chk["abs_diff_val"].max() == 0 and chk["abs_diff_holdout"].max() == 0


def test_fold_averaged_difference():
    rng = np.random.default_rng(7)
    n = 20000
    base = rng.random(n) < 0.03
    a = [base ^ (rng.random(n) < 0.002) for _ in range(5)]
    b = [base ^ (rng.random(n) < 0.002) for _ in range(5)]
    out = hyp.fold_averaged_difference(a, b, margin=0.002)
    assert out["diff"] == pytest.approx(np.mean([x.mean() - y.mean() for x, y in zip(a, b)]))
    assert out["ci_low"] < 0 < out["ci_high"] and out["p_value"] > 0.01 and out["equivalent"]
    shifted = [x | (rng.random(n) < 0.01) for x in a]
    worse = hyp.fold_averaged_difference(shifted, b, margin=0.002)
    assert worse["p_value"] < 1e-6 and not worse["equivalent"]
