"""Figures of the PES analyses (300 DPI PNG, same academic style as src.visualization).

Colors: electrons and jets take the first two slots of a colorblind-validated categorical palette
(blue, orange); method comparisons use the first three slots, the largest set validated for every
pair; correlations use a blue - gray - red diverging map centered at 0. Text stays in neutral inks.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from src.visualization import set_academic_style

CLASS_COLORS = {"electron": "#257de0", "jet": "#f47230"}
CLASS_LABELS = {"electron": "Elétron (sinal)", "jet": "Jato (fundo)"}
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]  # validated for every pair (scatter, dots)
LINE_COLORS = SERIES_COLORS + ["#f2a600"]  # 4th slot: validated for adjacent series (lines)
FAMILY_COLORS = {"Linear": SERIES_COLORS[0], "Quadrático": SERIES_COLORS[1], "CNN1D": SERIES_COLORS[2]}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e3e3e3"
HIGHLIGHT_MUTED = "#c4c4c4"
DIVERGING = LinearSegmentedColormap.from_list("pes_diverging", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8b", "#a3221f"])
DPI = 300

Boundaries = Sequence[Tuple[str, int, int]]


def _finish(fig, save_path: Optional[str], show: bool) -> Optional[str]:
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def _style_axis(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _draw_layers(ax, boundaries: Boundaries, label: bool = True, y_text: float = 1.0) -> None:
    """Thin separators between calorimeter layers and the layer names on top of the axis."""
    for name, start, stop in boundaries:
        if start > 0:
            ax.axvline(start - 0.5, color=INK_SECONDARY, linewidth=0.6, linestyle=(0, (3, 3)), alpha=0.6)
        if label and stop - start > 0:
            ax.text((start + stop - 1) / 2, y_text, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=INK_SECONDARY)


def plot_event_census(moments: pd.DataFrame, boundaries: Boundaries, title: str,
                      save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Fraction of events with ring value 0 and < 0, per ring and class (hurdle mass pi_0)."""
    set_academic_style()
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    width = 0.4
    for ax, col, ylabel in zip(axes, ["frac_zero", "frac_negative"], ["Fração = 0", "Fração < 0"]):
        for offset, cls in zip([-width / 2, width / 2], ["electron", "jet"]):
            d = moments[moments["class"] == cls].sort_values("ring")
            ax.bar(d["ring"] + offset, d[col], width=width * 0.9, color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
        ax.set_ylabel(ylabel)
        _style_axis(ax)
        _draw_layers(ax, boundaries, label=ax is axes[0])
    axes[0].legend(loc="upper left", frameon=False)
    axes[1].set_xlabel("Índice do anel")
    fig.suptitle(title, fontweight="bold", y=1.02)
    return _finish(fig, save_path, show)


def plot_ring_moments(moments: pd.DataFrame, boundaries: Boundaries, title: str,
                      save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Small multiples of mean, standard deviation, skewness and excess kurtosis per ring."""
    set_academic_style()
    panels = [("mean", "Média", "linear"), ("std", "Desvio-padrão", "linear"),
              ("skewness", "Assimetria", "symlog"), ("excess_kurtosis", "Curtose em excesso", "symlog")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), sharex=True)
    for ax, (col, label, scale) in zip(axes.ravel(), panels):
        for cls in ["electron", "jet"]:
            d = moments[moments["class"] == cls].sort_values("ring")
            ax.plot(d["ring"], d[col], color=CLASS_COLORS[cls], linewidth=2, marker="o", markersize=4,
                    label=CLASS_LABELS[cls])
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=1.0)
            ax.axhline(0, color=INK_SECONDARY, linewidth=0.6)
        ax.set_title(label, fontsize=11)
        _style_axis(ax)
        _draw_layers(ax, boundaries, label=ax in axes[0])
    for ax in axes[1]:
        ax.set_xlabel("Índice do anel")
    axes[0, 0].legend(loc="upper right", frameon=False)
    fig.suptitle(title, fontweight="bold", y=1.02)
    return _finish(fig, save_path, show)


def plot_ring_fits(X: np.ndarray, y: np.ndarray, fits: pd.DataFrame, rings: Sequence[int], ring_names: Sequence[str],
                   title: str, save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Histogram of the positive part of selected rings with the MLE Gamma (solid) and Beta (dashed) fits.

    Bottom row: Q-Q plot of the positive part against the MLE Gamma of each class.
    """
    set_academic_style()
    y = np.asarray(y).ravel()
    n = len(rings)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 6.4), squeeze=False)
    for col, ring in enumerate(rings):
        ax_h, ax_q = axes[0, col], axes[1, col]
        for cls, label in [("electron", 1), ("jet", 0)]:
            x = X[y == label, ring]
            pos = x[x > 0]
            f = fits[(fits["ring"] == ring) & (fits["class"] == cls)].iloc[0]
            if len(pos) == 0:
                continue
            hi = np.quantile(pos, 0.995)
            bins = np.linspace(0, hi, 60)
            ax_h.hist(pos, bins=bins, density=True, histtype="step", linewidth=1.2, color=CLASS_COLORS[cls], alpha=0.9)
            grid = np.linspace(hi / 400, hi, 400)
            if np.isfinite(f["gamma_k_mle"]):
                ax_h.plot(grid, stats.gamma.pdf(grid, f["gamma_k_mle"], 0, f["gamma_theta_mle"]), color=CLASS_COLORS[cls], linewidth=2)
                probs = (np.arange(1, 201) - 0.5) / 200
                ax_q.plot(stats.gamma.ppf(probs, f["gamma_k_mle"], 0, f["gamma_theta_mle"]), np.quantile(pos, probs),
                          linestyle="none", marker="o", markersize=3, color=CLASS_COLORS[cls])
            if np.isfinite(f["beta_a_mle"]):
                ax_h.plot(grid[grid < 1], stats.beta.pdf(grid[grid < 1], f["beta_a_mle"], f["beta_b_mle"]),
                          color=CLASS_COLORS[cls], linewidth=1.6, linestyle="--")
        ax_h.set_title(ring_names[col], fontsize=10)
        ax_h.set_xlabel("Energia normalizada (x > 0)")
        ax_h.set_yscale("log")
        lims = [min(ax_q.get_xlim()[0], ax_q.get_ylim()[0]), max(ax_q.get_xlim()[1], ax_q.get_ylim()[1])]
        ax_q.plot(lims, lims, color=INK_SECONDARY, linewidth=0.8)
        ax_q.set_xlabel("Quantil Gama (MV)")
        for ax in (ax_h, ax_q):
            _style_axis(ax)
    axes[0, 0].set_ylabel("Densidade")
    axes[1, 0].set_ylabel("Quantil empírico")
    handles = [plt.Line2D([], [], color=CLASS_COLORS[c], linewidth=2, label=CLASS_LABELS[c]) for c in ["electron", "jet"]]
    handles += [plt.Line2D([], [], color=INK, linewidth=2, label="Gama (MV)"),
                plt.Line2D([], [], color=INK, linewidth=1.6, linestyle="--", label="Beta (MV)"),
                plt.Line2D([], [], color=INK, linewidth=1.2, alpha=0.7, label="Histograma")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, fontweight="bold", y=1.05)
    return _finish(fig, save_path, show)


def plot_correlation_matrices(corr: Dict[str, np.ndarray], boundaries: Boundaries, title: str,
                              save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Side-by-side ring correlation matrices, diverging scale fixed to [-1, 1]."""
    set_academic_style()
    fig, axes = plt.subplots(1, len(corr), figsize=(6.2 * len(corr), 5.6), squeeze=False)
    cmap = DIVERGING.with_extremes(bad="#ffffff")
    im = None
    for ax, (name, R) in zip(axes[0], corr.items()):
        im = ax.imshow(np.ma.masked_invalid(R), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        for _, start, _ in boundaries:
            if start > 0:
                ax.axhline(start - 0.5, color=INK, linewidth=0.5)
                ax.axvline(start - 0.5, color=INK, linewidth=0.5)
        ticks = [(s + e - 1) / 2 for _, s, e in boundaries]
        ax.set_xticks(ticks, [b[0] for b in boundaries], rotation=90, fontsize=8)
        ax.set_yticks(ticks, [b[0] for b in boundaries], fontsize=8)
        ax.set_title(name, fontsize=11)
        ax.spines[:].set_visible(False)
    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, pad=0.02)
    cbar.set_label("Correlação de Pearson")
    fig.suptitle(title, fontweight="bold")
    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def plot_covariance_conditioning(eigenvalues: Dict[str, np.ndarray], sweep: pd.DataFrame, chosen_alpha: float, title: str,
                                 save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Left: eigenvalue spectra (log); right: d^2 of the Tikhonov-regularized C against alpha."""
    set_academic_style()
    fig, (ax_e, ax_d) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for color, (name, eig) in zip(SERIES_COLORS, eigenvalues.items()):
        eig = np.sort(np.asarray(eig))[::-1]
        floor = eig[0] * 1e-18
        ax_e.semilogy(np.arange(1, len(eig) + 1), np.maximum(eig, floor), color=color, linewidth=2,
                      marker="o", markersize=4, label=name)
    ax_e.set_xlabel("Índice do autovalor")
    ax_e.set_ylabel("Autovalor de C")
    ax_e.set_title("Espectro da covariância (autovalor nulo na direção $\\mathbf{1}$)", fontsize=11)
    ax_e.legend(frameon=False)
    ax_d.semilogx(sweep["alpha"], sweep["d2"], color=SERIES_COLORS[0], linewidth=2, marker="o", markersize=5, label="$d^2(\\alpha)$")
    ax_d.axhline(sweep["d2_pinv"].iloc[0], color=INK_SECONDARY, linestyle="--", linewidth=1.2, label="limite $\\Delta s^T C^+ \\Delta s$")
    ax_d.axvline(chosen_alpha, color=INK, linewidth=0.8, linestyle=":", label=f"$\\alpha$ adotado = {chosen_alpha:g}")
    ax_d.set_xlabel("Regularização relativa $\\alpha$  ($\\varepsilon = \\alpha\\,\\mathrm{tr}(C)/M$)")
    ax_d.set_ylabel("$d^2$ (Mahalanobis)")
    ax_d.set_title("Estabilidade de $d^2$ com Tikhonov", fontsize=11)
    ax_d.legend(frameon=False)
    for ax in (ax_e, ax_d):
        _style_axis(ax)
    fig.suptitle(title, fontweight="bold", y=1.03)
    return _finish(fig, save_path, show)


def plot_ring_discrimination(disc: pd.DataFrame, highlight: Sequence[int], boundaries: Boundaries, title: str,
                             metric: str = "gini", highlight_label: str = "anéis mantidos na v2",
                             save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Univariate discrimination of every ring, with the rings of a reduced version highlighted."""
    set_academic_style()
    labels = {"gini": "|2 AUC − 1|", "fisher_ratio": "Razão de Fisher", "ks": "Distância KS"}
    fig, ax = plt.subplots(figsize=(13, 4.4))
    d = disc.sort_values("ring")
    kept = d["ring"].isin(set(int(i) for i in highlight))
    ax.bar(d.loc[~kept, "ring"], d.loc[~kept, metric], width=0.8, color=HIGHLIGHT_MUTED, label="demais anéis")
    ax.bar(d.loc[kept, "ring"], d.loc[kept, metric], width=0.8, color=SERIES_COLORS[0], label=highlight_label)
    ax.set_xlabel("Índice do anel (v0)")
    ax.set_ylabel(labels.get(metric, metric))
    ax.set_xlim(-1, len(d))
    _style_axis(ax)
    _draw_layers(ax, boundaries, y_text=1.01)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=2, frameon=False)
    ax.set_title(title, fontweight="bold", loc="left", pad=30)
    return _finish(fig, save_path, show)


def plot_reduction_curves(summary: pd.DataFrame, panels: Dict[str, pd.DataFrame], title: str, metric: str = "sp_eval",
                          ylabel: str = "SP na validação [%]", reference: Optional[Dict[str, float]] = None,
                          scale: float = 100.0, save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """SP (mean +/- std over folds) of the Fisher discriminant on the first k components, per method.

    ``panels`` maps a panel title (e.g. 'v0 (100 anéis)') to its summary table; ``reference`` adds a
    horizontal line per panel (e.g. the SP with all rings).
    """
    set_academic_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 4.6), sharey=True, squeeze=False)
    for ax, (panel, df) in zip(axes[0], panels.items()):
        for color, (method, d) in zip(SERIES_COLORS, df.groupby("method", sort=False)):
            d = d.sort_values("k")
            m, s = d[f"{metric}_mean"] * scale, d[f"{metric}_std"].fillna(0) * scale
            ax.plot(d["k"], m, color=color, linewidth=2, marker="o", markersize=4, label=method)
            ax.fill_between(d["k"], m - s, m + s, color=color, alpha=0.15, linewidth=0)
        if reference and panel in reference:
            ax.axhline(reference[panel] * scale, color=INK_SECONDARY, linestyle="--", linewidth=1.1, label="todos os anéis")
        ax.set_xscale("log")
        ax.set_xlabel("Número de componentes k")
        ax.set_title(panel, fontsize=11)
        _style_axis(ax)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(loc="lower right", frameon=False)
    fig.suptitle(title, fontweight="bold", y=1.03)
    return _finish(fig, save_path, show)


def plot_representation_comparison(summary: pd.DataFrame, title: str, metric: str = "sp_eval",
                                   xlabel: str = "SP na validação [%] (média ± desvio nos 5 folds)",
                                   references: Optional[Dict[str, float]] = None,
                                   save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Dot plot (mean +/- std over folds) of the SP per representation and linear classifier.

    Points instead of bars: the SPs differ by tenths of a point near 100 %, so the axis is not
    anchored at zero, and a bar would encode a length that means nothing. Representations are sorted
    by the first classifier; ``references`` draws labeled vertical lines (e.g. the CNN SP).
    """
    set_academic_style()
    d = summary.copy()
    if "classifier" not in d.columns:
        d["classifier"] = "Fisher"
    classifiers = list(dict.fromkeys(d["classifier"]))
    order = (d[d["classifier"] == classifiers[0]].sort_values(f"{metric}_mean")["representation"].tolist())
    ypos = {rep: i for i, rep in enumerate(order)}
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(order) + 1.8))
    offsets = np.linspace(-0.15, 0.15, len(classifiers)) if len(classifiers) > 1 else [0.0]
    lo, hi = np.inf, -np.inf
    for color, off, clf in zip(SERIES_COLORS, offsets, classifiers):
        c = d[d["classifier"] == clf]
        m, s = c[f"{metric}_mean"].to_numpy() * 100, c[f"{metric}_std"].fillna(0).to_numpy() * 100
        yy = np.array([ypos[r] for r in c["representation"]]) + off
        ax.errorbar(m, yy, xerr=s, fmt="o", color=color, markersize=8, ecolor=INK, elinewidth=1, capsize=3, label=clf)
        for mi, si, yi in zip(m, s, yy):
            ax.text(mi + si + 0.02, yi, f"{mi:.2f}", va="center", fontsize=8.5, color=INK)
        lo, hi = min(lo, float((m - s).min())), max(hi, float((m + s).max()))
    for label, value in (references or {}).items():
        ax.axvline(value * 100, color=INK_SECONDARY, linestyle="--", linewidth=1.1)
        ax.text(value * 100, len(order) - 0.45, f" {label}: {value * 100:.2f}", fontsize=8.5, color=INK_SECONDARY,
                va="bottom", ha="center")
        lo, hi = min(lo, value * 100), max(hi, value * 100)
    pad = max(0.12 * (hi - lo), 0.05)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(lo - pad, min(hi + 2.5 * pad, 100.0) if hi < 100.0 else hi + pad)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_xlabel(xlabel)
    _style_axis(ax)
    ax.grid(False, axis="y")
    if len(classifiers) > 1:
        ax.legend(loc="lower right", frameon=False)
    fig.suptitle(title, fontweight="bold")
    return _finish(fig, save_path, show)


def plot_component_scores(projections: Dict[str, np.ndarray], score_labels: Dict[str, str], title: str,
                          save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """What each method maximizes: PCA cumulative explained variance and PCD Fisher criterion per component."""
    set_academic_style()
    fig, axes = plt.subplots(1, len(projections), figsize=(5.6 * len(projections), 4.2), squeeze=False)
    for ax, color, (name, score) in zip(axes[0], SERIES_COLORS, projections.items()):
        k = np.arange(1, len(score) + 1)
        if score_labels[name] == "explained_variance":
            ax.plot(k, np.cumsum(score) / np.sum(score) * 100, color=color, linewidth=2, marker="o", markersize=3)
            ax.set_ylabel("Variância explicada acumulada [%]")
        else:
            ax.semilogy(k, score, color=color, linewidth=2, marker="o", markersize=3)
            ax.set_ylabel("Critério de Fisher $J(w_k)$")
        ax.set_xlabel("Componente k")
        ax.set_title(name, fontsize=11)
        _style_axis(ax)
    fig.suptitle(title, fontweight="bold", y=1.03)
    return _finish(fig, save_path, show)


# ----------------------------------------------------------------------------- stage 3: detection
def _pct_axis_pd(ax, lo: float = 0.85) -> None:
    ax.set_ylim(lo * 100, 100.2)
    ax.set_ylabel("$P_D$ [%]")


def plot_roc_theory(panels: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]], pfa_grid: np.ndarray,
                    theory_d: Dict[str, float], points: Optional[Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None,
                    title: str = "", pd_floor: float = 0.85, save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Holdout ROC (mean +/- std over folds) per detector, the Gaussian ROC Q(Q^-1(P_FA) - d) and reference points.

    ``panels`` maps a panel title to {detector: (mean P_D, std P_D) on ``pfa_grid``}; ``theory_d`` gives the
    d of the dashed theoretical curve of each panel; ``points`` adds black markers {label: (P_FA, P_D)}.
    """
    set_academic_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 4.8), sharey=True, squeeze=False)
    markers = ["X", "P", "D"]
    for ax, (panel, curves) in zip(axes[0], panels.items()):
        for color, (name, (m, s)) in zip(LINE_COLORS, curves.items()):
            ax.plot(pfa_grid * 100, m * 100, color=color, linewidth=2, label=name)
            ax.fill_between(pfa_grid * 100, (m - s) * 100, (m + s) * 100, color=color, alpha=0.15, linewidth=0)
        if panel in theory_d:
            d = theory_d[panel]
            ax.plot(pfa_grid * 100, stats.norm.sf(stats.norm.isf(pfa_grid) - d) * 100, color=INK, linewidth=1.4,
                    linestyle="--", label=f"Gaussiana, $d$ = {d:.2f}")
        for marker, (label, (fa, pd_)) in zip(markers, (points or {}).get(panel, {}).items()):
            ax.plot(np.asarray(fa) * 100, np.asarray(pd_) * 100, linestyle="none", marker=marker, markersize=8,
                    color=INK, markeredgecolor="#ffffff", markeredgewidth=0.8, label=label)
        ax.set_xscale("log")
        ax.set_xlim(pfa_grid.min() * 100, pfa_grid.max() * 100)
        _pct_axis_pd(ax, pd_floor)
        ax.set_xlabel("$P_{FA}$ [%] (escala log)")
        ax.set_title(panel, fontsize=11)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        _style_axis(ax)
    fig.suptitle(title, fontweight="bold", y=1.02)
    return _finish(fig, save_path, show)


def plot_equivalent_d_curves(panels: Dict[str, Dict[str, np.ndarray]], pfa_grid: np.ndarray, theory_d: Dict[str, float],
                             binormal: Optional[Dict[str, np.ndarray]] = None,
                             points: Optional[Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = None,
                             title: str = "", save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """d_eq = Q^-1(P_FA) - Q^-1(P_D) along the holdout ROC of each detector.

    Constant (= d, dashed) for Gaussian classes with a common covariance; the dotted line is the binormal
    model of the Fisher statistic (unequal variances make it a straight line in Q^-1(P_FA)).
    """
    set_academic_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6 * len(panels), 4.6), sharey=True, squeeze=False)
    markers = ["X", "P", "D"]
    for ax, (panel, curves) in zip(axes[0], panels.items()):
        for color, (name, deq) in zip(LINE_COLORS, curves.items()):
            ax.plot(pfa_grid * 100, deq, color=color, linewidth=2, label=name)
        if panel in theory_d:
            ax.axhline(theory_d[panel], color=INK, linestyle="--", linewidth=1.3, label=f"$d$ do modelo = {theory_d[panel]:.2f}")
        if binormal and panel in binormal:
            ax.plot(pfa_grid * 100, binormal[panel], color=INK_SECONDARY, linestyle=":", linewidth=1.6, label="binormal (Fisher)")
        for marker, (label, (fa, deq)) in zip(markers, (points or {}).get(panel, {}).items()):
            ax.plot(np.asarray(fa) * 100, deq, linestyle="none", marker=marker, markersize=8, color=INK,
                    markeredgecolor="#ffffff", markeredgewidth=0.8, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("$P_{FA}$ [%] (escala log)")
        ax.set_title(panel, fontsize=11)
        ax.legend(loc="best", frameon=False, fontsize=9)
        _style_axis(ax)
    axes[0, 0].set_ylabel("$d_{eq} = Q^{-1}(P_{FA}) - Q^{-1}(P_D)$")
    fig.suptitle(title, fontweight="bold", y=1.02)
    return _finish(fig, save_path, show)


def plot_statistic_distributions(panels: Dict[str, Tuple[np.ndarray, np.ndarray, object]], title: str = "",
                                 save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Histogram of the detection statistic under H1 and H0 with the Gaussian N(mu_k, sigma_k^2) of each class.

    ``panels`` maps a title to (y, scores, BinormalFit).
    """
    set_academic_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 4.4), squeeze=False)
    for ax, (panel, (y, s, fit)) in zip(axes[0], panels.items()):
        y = np.asarray(y).ravel()
        lo, hi = np.quantile(s, [0.001, 0.999])
        bins = np.linspace(lo, hi, 90)
        grid = np.linspace(lo, hi, 400)
        top = 0.0
        for cls, label, mu, sigma in [("electron", 1, fit.mu1, fit.sigma1), ("jet", 0, fit.mu0, fit.sigma0)]:
            n, _, _ = ax.hist(s[y == label], bins=bins, density=True, histtype="step", linewidth=1.4,
                              color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
            top = max(top, float(np.max(n)))
            ax.plot(grid, stats.norm.pdf(grid, mu, sigma), color=CLASS_COLORS[cls], linewidth=1.4, linestyle="--")
        ax.set_yscale("log")
        ax.set_ylim(top * 2e-3, top * 2.0)
        ax.set_xlabel("Estatística de teste $T(\\mathbf{x})$")
        ax.set_title(f"{panel}\n$\\sigma_0/\\sigma_1$ = {fit.slope:.2f}", fontsize=10.5)
        _style_axis(ax)
    axes[0, 0].set_ylabel("Densidade (log)")
    handles = [plt.Line2D([], [], color=CLASS_COLORS[c], linewidth=1.6, label=CLASS_LABELS[c]) for c in ["electron", "jet"]]
    handles.append(plt.Line2D([], [], color=INK, linewidth=1.4, linestyle="--", label="Gaussiana ajustada"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontweight="bold", y=1.09)
    return _finish(fig, save_path, show)


def plot_detector_comparison(summary: pd.DataFrame, title: str, metric: str = "sp_holdout",
                             xlabel: str = "SP no holdout [%] (limiar da validação; média ± desvio nos 5 folds)",
                             save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Dot plot of the holdout SP per detector, colored by family, with the MACs in the label.

    ``summary`` needs the columns detector, family, n_macs, <metric>_mean and <metric>_std.
    """
    set_academic_style()
    d = summary.sort_values(f"{metric}_mean").reset_index(drop=True)
    families = list(dict.fromkeys(summary["family"]))
    colors = {f: FAMILY_COLORS.get(f, c) for f, c in zip(families, SERIES_COLORS)}
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(d) + 1.8))
    m, s = d[f"{metric}_mean"] * 100, d[f"{metric}_std"].fillna(0) * 100
    for fam in families:
        sel = d["family"] == fam
        ax.errorbar(m[sel], np.flatnonzero(sel), xerr=s[sel], fmt="o", color=colors[fam], markersize=8, ecolor=INK,
                    elinewidth=1, capsize=3, label=fam)
    lo, hi = float((m - s).min()), float((m + s).max())
    pad = max(0.12 * (hi - lo), 0.05)
    for yi, (mi, si) in enumerate(zip(m, s)):
        ax.text(mi + si + 0.15 * pad, yi, f"{mi:.2f}", va="center", fontsize=8.5, color=INK)
    labels = [f"{r.detector}  ({int(r.n_macs):,} MACs)".replace(",", ".") if pd.notna(r.n_macs) else r.detector
              for r in d.itertuples()]
    ax.set_yticks(range(len(d)), labels)
    ax.set_xlim(lo - pad, min(hi + 2.5 * pad, 100.0) if hi < 100.0 else hi + pad)
    ax.set_xlabel(xlabel)
    _style_axis(ax)
    ax.grid(False, axis="y")
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle(title, fontweight="bold")
    return _finish(fig, save_path, show)


# ----------------------------------------------------------------------------- stage 2: uncertainty and tests
def plot_sp_uncertainty(summary: pd.DataFrame, per_fold: pd.DataFrame, title: str, level_z: float = 1.96,
                        save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """SP on the holdout per model: fold mean (large dot), the 5 fold models (small dots), the 95 % holdout
    sampling interval of the delta method (thick bar) and the 95 % interval of the mean over folds (thin bar).

    ``summary`` needs model, family, sp_mean, sigma_sampling, se_mean; ``per_fold`` needs model and sp.
    """
    set_academic_style()
    d = summary.sort_values("sp_mean").reset_index(drop=True)
    families = list(dict.fromkeys(summary["family"]))
    colors = {f: FAMILY_COLORS.get(f, c) for f, c in zip(families, SERIES_COLORS)}
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(d) + 1.8))
    for i, r in d.iterrows():
        c = colors[r.family]
        m = r.sp_mean * 100
        ax.plot([m - level_z * r.se_mean * 100, m + level_z * r.se_mean * 100], [i, i], color=INK, linewidth=1)
        ax.plot([m - level_z * r.sigma_sampling * 100, m + level_z * r.sigma_sampling * 100], [i, i], color=c,
                linewidth=5, alpha=0.45, solid_capstyle="butt")
        folds = per_fold[per_fold["model"] == r.model]["sp"] * 100
        ax.plot(folds, np.full(len(folds), i + 0.22), linestyle="none", marker="o", markersize=3.5, color=c, alpha=0.8)
        ax.plot([m], [i], marker="o", markersize=9, linestyle="none", color=c, markeredgecolor="#ffffff", markeredgewidth=1,
                label=r.family if r.family not in ax.get_legend_handles_labels()[1] else None)
        ax.text(m + level_z * max(r.se_mean, r.sigma_sampling) * 100 + 0.03, i, f"{m:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(d)), d["model"])
    ax.set_ylim(-0.6, len(d) - 0.2)
    ax.set_xlabel("SP no holdout [%]: barra grossa = IC 95 % da amostragem do holdout (Delta); fina = IC 95 % da média dos folds")
    _style_axis(ax)
    ax.grid(False, axis="y")
    ax.legend(loc="lower right", frameon=False)
    fig.suptitle(title, fontweight="bold")
    return _finish(fig, save_path, show)


def plot_fa_posteriors(posteriors: Dict[str, Dict[str, Tuple[int, int]]], title: str, x_max_pct: Optional[float] = None,
                       save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Jeffreys posteriors Beta(k + 1/2, n - k + 1/2) of P_FA at each working point (one panel per point).

    ``posteriors`` maps a panel title to {model: (k accepted jets, n jets)}; the shaded band is the 95 %
    credible interval.
    """
    set_academic_style()
    fig, axes = plt.subplots(1, len(posteriors), figsize=(5.2 * len(posteriors), 4.0), squeeze=False)
    for ax, (panel, models) in zip(axes[0], posteriors.items()):
        los = [stats.beta.ppf(0.0005, k + 0.5, n - k + 0.5) for k, n in models.values()]
        his = [stats.beta.ppf(0.9995, k + 0.5, n - k + 0.5) for k, n in models.values()]
        grid = np.linspace(min(los), max(his), 600)
        peak = 0.0
        for color, (name, (k, n)) in zip(LINE_COLORS, models.items()):
            dens = stats.beta.pdf(grid, k + 0.5, n - k + 0.5)
            peak = max(peak, float(dens.max()) / 100)
            lo, hi = stats.beta.ppf([0.025, 0.975], k + 0.5, n - k + 0.5)
            ax.plot(grid * 100, dens / 100, color=color, linewidth=2, label=f"{name}: {k}/{n}")
            band = (grid >= lo) & (grid <= hi)
            ax.fill_between(grid[band] * 100, 0, dens[band] / 100, color=color, alpha=0.15, linewidth=0)
        ax.set_xlabel("$P_{FA}$ [%]")
        ax.set_title(panel, fontsize=11)
        if x_max_pct:
            ax.set_xlim(right=x_max_pct)
        ax.set_ylim(0, peak * 1.45)
        ax.legend(loc="upper center", frameon=False, fontsize=8.5, ncol=1)
        _style_axis(ax)
    axes[0, 0].set_ylabel("Densidade a posteriori (por p.p.)")
    fig.suptitle(title, fontweight="bold", y=1.03)
    return _finish(fig, save_path, show)


def plot_paired_differences(df: pd.DataFrame, title: str, save_path: Optional[str] = None, show: bool = False) -> Optional[str]:
    """Forest plot of the paired P_FA difference (A - B) per operating point and fold, with the 95 % CI and the
    equivalence margin (+/- delta, shaded); one panel per comparison. Filled markers: McNemar rejects H0 after Holm.

    ``df`` needs comparison, operating_point, fold, diff, diff_ci_low, diff_ci_high, margin, p_holm (jets only).
    """
    set_academic_style()
    comps = list(dict.fromkeys(df["comparison"]))
    ops = list(dict.fromkeys(df["operating_point"]))
    n_rows = len(ops) * df["fold"].nunique()
    fig, axes = plt.subplots(1, len(comps), figsize=(5.4 * len(comps), 0.28 * n_rows + 2.2), sharey=True, squeeze=False)
    for ax, comp in zip(axes[0], comps):
        d = df[df["comparison"] == comp]
        ylabels, y = [], 0
        for op_i, op in enumerate(ops):
            dd = d[d["operating_point"] == op].sort_values("fold")
            margin = float(dd["margin"].iloc[0]) * 100
            ax.fill_betweenx([y - 0.5, y + len(dd) - 0.5], -margin, margin, color=GRID, alpha=0.7, linewidth=0)
            for _, r in dd.iterrows():
                sig = r["p_holm"] < 0.05
                ax.plot([r["diff_ci_low"] * 100, r["diff_ci_high"] * 100], [y, y], color=INK, linewidth=1)
                ax.plot([r["diff"] * 100], [y], marker="o", markersize=6, color=LINE_COLORS[op_i % len(LINE_COLORS)],
                        markerfacecolor=LINE_COLORS[op_i % len(LINE_COLORS)] if sig else "#ffffff", markeredgewidth=1.4)
                ylabels.append(f"{op} · fold {int(r['fold'])}")
                y += 1
        ax.axvline(0, color=INK_SECONDARY, linewidth=0.8)
        ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("$\\Delta P_{FA}$ = A − B [p.p.] (IC 95 %, Agresti-Min)")
        ax.set_title(comp, fontsize=10.5)
        _style_axis(ax)
        ax.grid(False, axis="y")
    handles = [plt.Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor=INK, label="McNemar rejeita $H_0$ (Holm, 5 %)"),
               plt.Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="#ffffff", label="não rejeita"),
               plt.Rectangle((0, 0), 1, 1, color=GRID, label="margem de equivalência ($\\varepsilon_{SP}$ = 0,1 p.p.)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, fontweight="bold", y=1.05)
    return _finish(fig, save_path, show)
