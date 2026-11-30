"""Uncertainty of P_D, P_FA and SP measured on a finite holdout at a fixed threshold.

With the threshold chosen on the validation set, the k1 accepted electrons among n1 and the k0 accepted
jets among n0 are independent binomials, so:

* CRLB. For Bernoulli(p) samples, I(p) = n / (p (1 - p)), and the MLE p^ = k / n is unbiased with
  Var{p^} = p (1 - p) / n = 1 / I(p): it attains the Cramer-Rao bound.
* Delta method. SP = (u v)^(1/4) ((u + v) / 2)^(1/2), u = P_D, v = 1 - P_FA. With
  d ln SP / du = 1 / (4u) + 1 / (2(u + v)) (and the same with v),
      Var{SP^} ~ (dSP/dP_D)^2 Var{P_D^} + (dSP/dP_FA)^2 Var{P_FA^}   (P_D^, P_FA^ independent).
* Bayes. With the Jeffreys prior Beta(1/2, 1/2), P | k ~ Beta(k + 1/2, n - k + 1/2); the credible
  interval stays inside [0, 1] and behaves well in the ROC tails (few accepted jets at tight working
  points), where the Gaussian approximation of the delta method is poorest. The SP posterior is obtained
  by Monte Carlo from the two independent Beta posteriors.
* Bootstrap. Resampling each class with replacement at a fixed threshold makes the accepted count
  Binomial(n, k/n), so it is drawn directly; it checks the linearization of the delta method.

The 5 fold models are scored on the same holdout events, so their spread measures the model variability
(training and validation threshold), while the binomial terms measure the holdout sampling; the mean of
the folds has standard error sqrt(sigma_sampling^2 + sigma_folds^2 / K) (the sampling error is common to
all folds and does not average out).
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from src.pes.sp import sp_index


def binomial_std(p, n):
    """sqrt(p (1 - p) / n): the CRLB standard deviation of k / n."""
    p = np.asarray(p, dtype=float)
    return np.sqrt(p * (1.0 - p) / n)


def sp_gradient(pd_, fa) -> Tuple[float, float]:
    """(dSP/dP_D, dSP/dP_FA) at (P_D, P_FA)."""
    u, v = float(pd_), 1.0 - float(fa)
    sp = float(sp_index(u, 1.0 - v))
    common = 1.0 / (2.0 * (u + v))
    return sp * (1.0 / (4.0 * u) + common), -sp * (1.0 / (4.0 * v) + common)


def sp_delta_std(pd_, fa, n1: int, n0: int) -> float:
    """Delta-method standard deviation of SP^ from the binomial variances of P_D^ and P_FA^."""
    g_pd, g_fa = sp_gradient(pd_, fa)
    return float(np.sqrt(g_pd**2 * binomial_std(pd_, n1) ** 2 + g_fa**2 * binomial_std(fa, n0) ** 2))


def jeffreys_interval(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    """Equal-tailed credible interval of Beta(k + 1/2, n - k + 1/2); 0 (1) as the lower (upper) end when k = 0 (n)."""
    a, b = k + 0.5, n - k + 0.5
    lo = 0.0 if k == 0 else float(stats.beta.ppf((1 - level) / 2, a, b))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - (1 - level) / 2, a, b))
    return lo, hi


def wald_interval(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    p = k / n
    z = stats.norm.isf((1 - level) / 2)
    s = float(binomial_std(p, n))
    return p - z * s, p + z * s


def sp_posterior_samples(k1: int, n1: int, k0: int, n0: int, n_samples: int = 100_000,
                         rng: Optional[np.random.Generator] = None, prior: Tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """Monte Carlo SP samples from the independent Beta posteriors of P_D and P_FA."""
    rng = rng or np.random.default_rng(0)
    a, b = prior
    pd_s = rng.beta(k1 + a, n1 - k1 + b, n_samples)
    fa_s = rng.beta(k0 + a, n0 - k0 + b, n_samples)
    return sp_index(pd_s, fa_s)


def sp_bootstrap_samples(k1: int, n1: int, k0: int, n0: int, n_boot: int = 20_000,
                         rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Stratified bootstrap of SP at a fixed threshold (accepted counts are Binomial(n, k / n))."""
    rng = rng or np.random.default_rng(1)
    return sp_index(rng.binomial(n1, k1 / n1, n_boot) / n1, rng.binomial(n0, k0 / n0, n_boot) / n0)


def metric_uncertainty(y_true: np.ndarray, scores: np.ndarray, threshold: float, level: float = 0.95,
                       n_samples: int = 100_000, seed: int = 0) -> Dict[str, float]:
    """P_D, P_FA and SP at ``threshold`` with CRLB, delta-method, Jeffreys/Beta and bootstrap uncertainties."""
    y = np.asarray(y_true).ravel()
    accept = np.asarray(scores).ravel() >= threshold
    n1, n0 = int(np.sum(y == 1)), int(np.sum(y == 0))
    k1, k0 = int(np.sum(accept[y == 1])), int(np.sum(accept[y == 0]))
    pd_, fa = k1 / n1, k0 / n0
    sp = float(sp_index(pd_, fa))
    z = stats.norm.isf((1 - level) / 2)
    delta = sp_delta_std(pd_, fa, n1, n0)
    rng = np.random.default_rng(seed)
    post = sp_posterior_samples(k1, n1, k0, n0, n_samples, rng)
    boot = sp_bootstrap_samples(k1, n1, k0, n0, n_samples, rng)
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    pd_lo, pd_hi = jeffreys_interval(k1, n1, level)
    fa_lo, fa_hi = jeffreys_interval(k0, n0, level)
    return {
        "k1": k1, "n1": n1, "k0": k0, "n0": n0, "pd": pd_, "fa": fa, "sp": sp,
        "pd_std_crlb": float(binomial_std(pd_, n1)), "fa_std_crlb": float(binomial_std(fa, n0)),
        "pd_ci_low": pd_lo, "pd_ci_high": pd_hi, "fa_ci_low": fa_lo, "fa_ci_high": fa_hi,
        "sp_std_delta": delta, "sp_ci_delta_low": sp - z * delta, "sp_ci_delta_high": sp + z * delta,
        "sp_std_bayes": float(post.std(ddof=1)), "sp_ci_bayes_low": float(np.quantile(post, q[0])),
        "sp_ci_bayes_high": float(np.quantile(post, q[1])),
        "sp_std_boot": float(boot.std(ddof=1)), "sp_ci_boot_low": float(np.quantile(boot, q[0])),
        "sp_ci_boot_high": float(np.quantile(boot, q[1])),
    }


def fold_variance_components(sp_per_fold: Sequence[float], sampling_std_per_fold: Sequence[float]) -> Dict[str, float]:
    """Between-fold (model) and holdout-sampling components of the uncertainty of the mean over folds."""
    sp = np.asarray(sp_per_fold, dtype=float)
    k = sp.size
    sigma_folds = float(sp.std(ddof=1)) if k > 1 else 0.0
    sigma_sampling = float(np.sqrt(np.mean(np.square(sampling_std_per_fold))))
    return {
        "sp_mean": float(sp.mean()), "sigma_folds": sigma_folds, "sigma_sampling": sigma_sampling,
        "se_mean": float(np.sqrt(sigma_sampling**2 + sigma_folds**2 / k)), "n_folds": int(k),
    }
