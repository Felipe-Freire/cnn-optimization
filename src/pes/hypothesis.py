"""Paired tests between two detectors on the same holdout events.

McNemar. For each class separately (electrons: P_D, jets: P_FA), the decisions of detectors A and B at
their own thresholds form a 2 x 2 table; only the discordant events matter: b = accepted by A only,
c = accepted by B only. Under H0 (same acceptance probability) b ~ Binomial(b + c, 1/2), and the exact
two-sided p-value is min(1, 2 P{X <= min(b, c)}). The chi-square version with continuity correction,
(|b - c| - 1)^2 / (b + c), is reported alongside.

Equivalence. Not rejecting H0 does not show that the detectors are equivalent. The paired difference of
acceptance rates, (b - c) / n, gets an Agresti-Min interval, and the two detectors are declared
equivalent at level alpha (TOST) when the (1 - 2 alpha) interval lies inside (-delta, delta). The margin
comes from the tolerance of the optimization, eps_SP = 0.1 p.p. of SP: through the SP gradient,
delta_FA = eps_SP / |dSP/dP_FA| and delta_PD = eps_SP / (dSP/dP_D) at the operating point.

Multiplicity. Holm's step-down correction over the family of tests of one comparison (folds x
operating points x classes).

Aggregating the folds. The 5 fold models are scored on the same holdout events, so the 5 per-fold tests
are not independent and cannot be combined as such. The events are: with d_i = (1/K) sum_k (A_ik - B_ik)
the fold-averaged decision difference of event i, the mean of d_i is the mean of the per-fold rate
differences and its standard error is std(d_i) / sqrt(n). This aggregated paired test averages out the
model (training) noise and has more power than any single fold.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.pes.uncertainty import sp_gradient

CLASS_KEYS = {1: "electron", 0: "jet"}


def mcnemar_test(accept_a: np.ndarray, accept_b: np.ndarray) -> Dict[str, float]:
    """Exact McNemar test on paired binary decisions (plus the continuity-corrected chi-square)."""
    a = np.asarray(accept_a, dtype=bool).ravel()
    b_ = np.asarray(accept_b, dtype=bool).ravel()
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_exact": 1.0, "chi2": 0.0, "p_chi2": 1.0}
    p_exact = float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n_disc, 0.5)))
    chi2 = (abs(b - c) - 1.0) ** 2 / n_disc
    return {"b": b, "c": c, "n_discordant": n_disc, "p_exact": p_exact, "chi2": float(chi2), "p_chi2": float(stats.chi2.sf(chi2, 1))}


def paired_rate_difference(accept_a: np.ndarray, accept_b: np.ndarray, level: float = 0.95) -> Tuple[float, float, float]:
    """(rate_A - rate_B, low, high) with the Agresti-Min interval (1/2 added to each cell of the 2 x 2 table)."""
    a = np.asarray(accept_a, dtype=bool).ravel()
    b_ = np.asarray(accept_b, dtype=bool).ravel()
    n = a.size
    b = np.sum(a & ~b_) + 0.5
    c = np.sum(~a & b_) + 0.5
    n_adj = n + 2.0
    diff = (b - c) / n_adj
    se = np.sqrt((b + c) - (b - c) ** 2 / n_adj) / n_adj
    z = stats.norm.isf((1 - level) / 2)
    raw = (np.sum(a) - np.sum(b_)) / n
    return float(raw), float(diff - z * se), float(diff + z * se)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def equivalence_margins(pd_, fa, sp_tolerance: float) -> Dict[str, float]:
    """Margins on P_D and P_FA equivalent to a change of ``sp_tolerance`` in SP at (P_D, P_FA)."""
    g_pd, g_fa = sp_gradient(pd_, fa)
    return {"electron": sp_tolerance / g_pd, "jet": sp_tolerance / abs(g_fa)}


def compare_decisions(y_true: np.ndarray, scores_a: np.ndarray, threshold_a: float, scores_b: np.ndarray,
                      threshold_b: float, margins: Optional[Dict[str, float]] = None, alpha: float = 0.05) -> pd.DataFrame:
    """McNemar and equivalence, per class, for A and B at their own thresholds on the same events."""
    y = np.asarray(y_true).ravel()
    acc_a = np.asarray(scores_a).ravel() >= threshold_a
    acc_b = np.asarray(scores_b).ravel() >= threshold_b
    rows = []
    for label, cls in CLASS_KEYS.items():
        m = y == label
        test = mcnemar_test(acc_a[m], acc_b[m])
        diff, lo95, hi95 = paired_rate_difference(acc_a[m], acc_b[m], 0.95)
        _, lo_tost, hi_tost = paired_rate_difference(acc_a[m], acc_b[m], 1 - 2 * alpha)
        margin = (margins or {}).get(cls, np.nan)
        rows.append({
            "class": cls, "rate_a": float(acc_a[m].mean()), "rate_b": float(acc_b[m].mean()), "diff": diff,
            "diff_ci_low": lo95, "diff_ci_high": hi95, "margin": margin,
            "equivalent": bool(np.isfinite(margin) and -margin < lo_tost and hi_tost < margin), **test,
        })
    return pd.DataFrame(rows)


def fold_averaged_difference(accept_a: Sequence[np.ndarray], accept_b: Sequence[np.ndarray], margin: float = np.nan,
                             alpha: float = 0.05) -> Dict[str, float]:
    """Paired test over events of the fold-averaged decision difference d_i = mean_k (A_ik - B_ik).

    Returns the mean difference, its standard error, the two-sided z-test p-value for H0: mean = 0, the 95 %
    interval and the TOST equivalence verdict ((1 - 2 alpha) interval inside (-margin, margin)).
    """
    d = np.mean([np.asarray(a, dtype=float) - np.asarray(b, dtype=float) for a, b in zip(accept_a, accept_b)], axis=0)
    n = d.size
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    z95 = stats.norm.isf(0.025)
    z_tost = stats.norm.isf(alpha)
    p = float(2 * stats.norm.sf(abs(mean) / se)) if se > 0 else (1.0 if mean == 0 else 0.0)
    return {
        "diff": mean, "se": se, "p_value": p, "ci_low": mean - z95 * se, "ci_high": mean + z95 * se,
        "margin": margin, "equivalent": bool(np.isfinite(margin) and -margin < mean - z_tost * se and mean + z_tost * se < margin),
        "n_events": int(n),
    }
