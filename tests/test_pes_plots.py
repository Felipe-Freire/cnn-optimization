"""PES: every figure function runs on synthetic data and writes its PNG."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from pes_synthetic import simplex_two_class
from src.pes import covariance as cov
from src.pes import descriptive as desc
from src.pes import detection as det
from src.pes import plots
from src.pes import reduction as red

BOUNDS = [("A", 0, 4), ("B", 4, 8), ("C", 8, 10)]


def _data():
    X, y = simplex_two_class(n_per_class=800, m=10)
    X[:50, 9] = 0.0
    return X, y


def test_descriptive_figures(tmp_path):
    X, y = _data()
    layers = ["A"] * 4 + ["B"] * 4 + ["C"] * 2
    moments = desc.ring_moments(X, y, layers)
    fits = desc.fit_ring_distributions(X, y, layers, rings=[0, 9])
    corr = {"Elétrons": desc.correlation_matrix(X[y == 1]), "Jatos": desc.correlation_matrix(X[y == 0])}
    disc = desc.ring_discrimination(X, y, layers)
    paths = [
        plots.plot_event_census(moments, BOUNDS, "census", save_path=str(tmp_path / "census.png")),
        plots.plot_ring_moments(moments, BOUNDS, "moments", save_path=str(tmp_path / "moments.png")),
        plots.plot_ring_fits(X, y, fits, [0, 9], ["anel 0", "anel 9"], "fits", save_path=str(tmp_path / "fits.png")),
        plots.plot_correlation_matrices(corr, BOUNDS, "corr", save_path=str(tmp_path / "corr.png")),
        plots.plot_ring_discrimination(disc, [0, 1, 4], BOUNDS, "disc", save_path=str(tmp_path / "disc.png")),
    ]
    for p in paths:
        assert (tmp_path / p.split("/")[-1]).stat().st_size > 10_000


def test_covariance_and_reduction_figures(tmp_path):
    X, y = _data()
    C = cov.pooled_covariance(X, y)
    s1, s0 = cov.class_means(X, y)
    sweep = det.d2_regularization_sweep(s1 - s0, C, [1e-1, 1e-4, 1e-8])
    plots.plot_covariance_conditioning({"combinada": cov.conditioning_report(C)["eigenvalues"]}, sweep, 1e-6, "cond",
                                       save_path=str(tmp_path / "cond.png"))
    idx = np.random.default_rng(0).permutation(len(y))
    folds = [(idx[:1200], idx[1200:]), (idx[400:], idx[:400])]
    df = red.cross_validated_reduction(X, y, {"PCA": red.fit_pca, "PCD (Fisher)": red.fit_pcd_fisher}, [1, 2, 5], folds)
    summary = red.summarize_folds(df, ["method", "k"])
    plots.plot_reduction_curves(summary, {"v2": summary, "v0": summary}, "curves", reference={"v2": 0.9},
                                save_path=str(tmp_path / "curves.png"))
    reps = red.evaluate_representations({"bruto": (X, None, None), "PCD-3": (X, red.fit_pcd_fisher, 3)}, y, folds,
                                        classifiers=("Fisher", "Logística"))
    plots.plot_representation_comparison(red.summarize_folds(reps, ["representation", "classifier"]), "reps",
                                         references={"CNN": 0.95}, save_path=str(tmp_path / "reps.png"))
    pca, pcd = red.fit_pca(X), red.fit_pcd_fisher(X, y)
    plots.plot_component_scores({"PCA": pca.score, "PCD": pcd.score}, {"PCA": pca.score_name, "PCD": pcd.score_name},
                                "scores", save_path=str(tmp_path / "scores.png"))
    for name in ["cond", "curves", "reps", "scores"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000


def test_uncertainty_figures(tmp_path):
    summary = pd.DataFrame({"model": ["A", "B"], "family": ["Linear", "CNN1D"], "sp_mean": [0.98, 0.977],
                            "sigma_sampling": [0.0011, 0.0012], "se_mean": [0.0012, 0.0013]})
    per_fold = pd.DataFrame({"model": ["A"] * 3 + ["B"] * 3, "sp": [0.979, 0.98, 0.981, 0.976, 0.977, 0.978]})
    plots.plot_sp_uncertainty(summary, per_fold, "unc", save_path=str(tmp_path / "unc.png"))
    plots.plot_fa_posteriors({"Tight": {"A": (150, 7713), "B": (170, 7713)}, "Loose": {"A": (200, 7713), "B": (270, 7713)}},
                             "post", save_path=str(tmp_path / "post.png"))
    rows = [{"comparison": c, "operating_point": op, "fold": k, "diff": 0.001 * k, "diff_ci_low": 0.001 * k - 0.002,
             "diff_ci_high": 0.001 * k + 0.002, "margin": 0.002, "p_holm": 0.01 if k == 2 else 0.5}
            for c in ["A × B", "C × B"] for op in ["Joelho", "Tight"] for k in (1, 2)]
    plots.plot_paired_differences(pd.DataFrame(rows), "forest", save_path=str(tmp_path / "forest.png"))
    for name in ["unc", "post", "forest"]:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
