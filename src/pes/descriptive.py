"""Per-ring statistics of the L1-normalized rings: moments, parametric fits and discrimination.

The rings of an event lie on the simplex (sum 1), so each ring is in [0, 1] when the cell energies
are non-negative, and may have a point mass at zero (empty rings, mostly in the outer EM1 and the
hadronic layers). The parametric model of each ring is therefore a hurdle model:

    p(x) = pi_0 * delta(x)  +  (1 - pi_0) * f(x; theta),   x > 0,

with pi_0 = P(x <= 0) estimated by the fraction of such events, and f a Gamma or a Beta density fitted
to the positive values by the method of moments and by maximum likelihood. Negative values (noise
in the cell energies) are counted separately and kept out of f.

Fit quality is reported by the Kolmogorov-Smirnov distance D and by the AIC. With ~3.8e4 events per
class the KS p-value rejects any parametric family, and with parameters estimated on the same data
it is not calibrated (Lilliefors); D and the AIC are what compare the families.
"""

import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

CLASS_KEYS = {1: "electron", 0: "jet"}


def _class_masks(y: np.ndarray) -> Dict[str, np.ndarray]:
    y = np.asarray(y).ravel()
    return {name: y == label for label, name in CLASS_KEYS.items()}


def event_sum_census(X: np.ndarray, atol: float = 1e-6) -> Dict[str, float]:
    """Fractions of events whose normalized rings sum to 1, to 0 (all rings zero) or to -1.

    ``norm1`` divides by |sum|, so an event with negative total energy ends up summing to -1;
    only the events summing to 1 are on the simplex.
    """
    s = np.asarray(X, dtype=float).sum(axis=1)
    on_simplex = np.isclose(s, 1.0, atol=atol)
    zero = np.isclose(s, 0.0, atol=atol)
    minus_one = np.isclose(s, -1.0, atol=atol)
    return {
        "n_events": int(len(s)),
        "frac_sum_one": float(on_simplex.mean()),
        "frac_sum_zero": float(zero.mean()),
        "frac_sum_minus_one": float(minus_one.mean()),
        "frac_other": float(1.0 - on_simplex.mean() - zero.mean() - minus_one.mean()),
        "max_abs_deviation_from_one": float(np.max(np.abs(s[on_simplex] - 1.0))) if on_simplex.any() else np.nan,
    }


def ring_moments(X: np.ndarray, y: np.ndarray, layers: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Sample moments of each ring per class.

    Columns: ring, layer, class, n, mean, var (ddof=1), std, skewness and excess kurtosis (both
    bias-corrected), frac_zero, frac_negative, frac_nonpositive, min, max. A constant ring has
    NaN skewness and kurtosis.
    """
    X = np.asarray(X, dtype=float)
    layers = np.asarray(layers) if layers is not None else np.full(X.shape[1], "")
    rows = []
    for cls, mask in _class_masks(y).items():
        Xc = X[mask]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            skew = stats.skew(Xc, axis=0, bias=False)
            kurt = stats.kurtosis(Xc, axis=0, fisher=True, bias=False)
        for i in range(X.shape[1]):
            x = Xc[:, i]
            constant = np.ptp(x) == 0
            rows.append({
                "ring": i, "layer": layers[i], "class": cls, "n": int(len(x)),
                "mean": float(x.mean()), "var": float(x.var(ddof=1)), "std": float(x.std(ddof=1)),
                "skewness": np.nan if constant else float(skew[i]),
                "excess_kurtosis": np.nan if constant else float(kurt[i]),
                "frac_zero": float(np.mean(x == 0)), "frac_negative": float(np.mean(x < 0)),
                "frac_nonpositive": float(np.mean(x <= 0)),
                "min": float(x.min()), "max": float(x.max()),
            })
    return pd.DataFrame(rows)


def gamma_moments(x: np.ndarray) -> Tuple[float, float]:
    """Method of moments for Gamma(k, theta): k = m^2 / v, theta = v / m."""
    m, v = float(np.mean(x)), float(np.var(x, ddof=1))
    return m * m / v, v / m


def gamma_mle(x: np.ndarray) -> Tuple[float, float]:
    """Maximum likelihood Gamma(k, theta) with the location fixed at 0."""
    k, _, theta = stats.gamma.fit(x, floc=0)
    return float(k), float(theta)


def beta_moments(x: np.ndarray) -> Tuple[float, float]:
    """Method of moments for Beta(a, b) on (0, 1): a = m c, b = (1 - m) c, c = m (1 - m) / v - 1."""
    m, v = float(np.mean(x)), float(np.var(x, ddof=1))
    c = m * (1.0 - m) / v - 1.0
    return m * c, (1.0 - m) * c


def beta_mle(x: np.ndarray, start: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
    """Maximum likelihood Beta(a, b) on (0, 1), started from the method of moments."""
    a0, b0 = start if start is not None else beta_moments(x)
    a, b, _, _ = stats.beta.fit(x, max(a0, 1e-3), max(b0, 1e-3), floc=0, fscale=1)
    return float(a), float(b)


def _aic(loglik: float, n_params: int = 2) -> float:
    return 2.0 * n_params - 2.0 * loglik


def fit_ring_distribution(x: np.ndarray, min_positive: int = 30) -> Dict[str, float]:
    """Hurdle fit of one ring: mass at x <= 0 plus Gamma and Beta fits of the positive part.

    The Gamma is fitted to x > 0 and the Beta to 0 < x < 1; their AICs are compared only when both
    use the same events (no x >= 1), which is the case for rings of events on the simplex unless a
    single ring holds the whole energy.
    """
    x = np.asarray(x, dtype=float)
    pos = x[x > 0]
    unit = pos[pos < 1]
    out: Dict[str, float] = {
        "n": int(len(x)), "pi0": float(np.mean(x <= 0)), "frac_zero": float(np.mean(x == 0)),
        "frac_negative": float(np.mean(x < 0)), "frac_ge_one": float(np.mean(x >= 1)), "n_positive": int(len(pos)),
    }
    nan_fit = dict.fromkeys([
        "gamma_k_mom", "gamma_theta_mom", "gamma_k_mle", "gamma_theta_mle", "gamma_ks", "gamma_aic",
        "beta_a_mom", "beta_b_mom", "beta_a_mle", "beta_b_mle", "beta_ks", "beta_aic",
    ], np.nan)
    out.update(nan_fit)
    out["best_family"] = "n/a"
    if len(pos) < min_positive or np.ptp(pos) == 0:
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        k_mom, th_mom = gamma_moments(pos)
        k_mle, th_mle = gamma_mle(pos)
        out.update({
            "gamma_k_mom": k_mom, "gamma_theta_mom": th_mom, "gamma_k_mle": k_mle, "gamma_theta_mle": th_mle,
            "gamma_ks": float(stats.kstest(pos, "gamma", args=(k_mle, 0, th_mle)).statistic),
            "gamma_aic": _aic(float(np.sum(stats.gamma.logpdf(pos, k_mle, 0, th_mle)))),
        })
        if len(unit) >= min_positive and np.ptp(unit) > 0:
            a_mom, b_mom = beta_moments(unit)
            a_mle, b_mle = beta_mle(unit, (a_mom, b_mom))
            out.update({
                "beta_a_mom": a_mom, "beta_b_mom": b_mom, "beta_a_mle": a_mle, "beta_b_mle": b_mle,
                "beta_ks": float(stats.kstest(unit, "beta", args=(a_mle, b_mle)).statistic),
                "beta_aic": _aic(float(np.sum(stats.beta.logpdf(unit, a_mle, b_mle)))),
            })

    comparable = len(unit) == len(pos) and np.isfinite(out["beta_aic"])
    out["best_family"] = ("beta" if out["beta_aic"] < out["gamma_aic"] else "gamma") if comparable else "gamma"
    return out


def fit_ring_distributions(
    X: np.ndarray, y: np.ndarray, layers: Optional[Sequence[str]] = None, rings: Optional[Sequence[int]] = None
) -> pd.DataFrame:
    """``fit_ring_distribution`` for each ring (or the listed ``rings``) and class."""
    X = np.asarray(X, dtype=float)
    layers = np.asarray(layers) if layers is not None else np.full(X.shape[1], "")
    rings = range(X.shape[1]) if rings is None else rings
    rows = []
    for cls, mask in _class_masks(y).items():
        for i in rings:
            rows.append({"ring": int(i), "layer": layers[i], "class": cls, **fit_ring_distribution(X[mask, i])})
    return pd.DataFrame(rows)


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson correlation between rings; NaN on rows/columns of constant rings."""
    C = np.atleast_2d(np.cov(np.asarray(X, dtype=float), rowvar=False))
    sd = np.sqrt(np.diag(C))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = C / np.outer(sd, sd)
    R[:, sd == 0] = np.nan
    R[sd == 0, :] = np.nan
    return R


def ring_discrimination(X: np.ndarray, y: np.ndarray, layers: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Univariate separation of electrons and jets by each ring.

    fisher_ratio = (mu_e - mu_j)^2 / (var_e + var_j); auc = P(x_e > x_j) (above 0.5 when electrons
    have the larger values); gini = |2 auc - 1|; ks = two-sample Kolmogorov-Smirnov distance.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    layers = np.asarray(layers) if layers is not None else np.full(X.shape[1], "")
    e, j = X[y == 1], X[y == 0]
    rows = []
    for i in range(X.shape[1]):
        var_sum = e[:, i].var(ddof=1) + j[:, i].var(ddof=1)
        auc = roc_auc_score(y, X[:, i]) if np.ptp(X[:, i]) > 0 else 0.5
        rows.append({
            "ring": i, "layer": layers[i],
            "mean_electron": float(e[:, i].mean()), "mean_jet": float(j[:, i].mean()),
            "fisher_ratio": float((e[:, i].mean() - j[:, i].mean()) ** 2 / var_sum) if var_sum > 0 else 0.0,
            "auc": float(auc), "gini": float(abs(2 * auc - 1)),
            "ks": float(stats.ks_2samp(e[:, i], j[:, i]).statistic),
        })
    df = pd.DataFrame(rows)
    df["rank_fisher"] = df["fisher_ratio"].rank(ascending=False, method="min").astype(int)
    df["rank_gini"] = df["gini"].rank(ascending=False, method="min").astype(int)
    return df
