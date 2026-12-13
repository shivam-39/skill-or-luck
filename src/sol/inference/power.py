"""Sample size and power for the one-sided z-test of mu > 0."""
import numpy as np
from scipy.stats import norm


def n_required(mu, sigma, alpha=0.05, power=0.8):
    """n = ((z_alpha + z_beta) sigma / mu)^2. mu, sigma in bb/hand."""
    return ((norm.ppf(1 - alpha) + norm.ppf(power)) * sigma / mu) ** 2


def power_theory(mu, sigma, n, alpha=0.05):
    """Phi(mu sqrt(n)/sigma - z_alpha)."""
    return norm.cdf(mu * np.sqrt(n) / sigma - norm.ppf(1 - alpha))


def interp_crossing(ns, powers, target=0.8):
    """n where the empirical power curve first crosses `target` (linear in log n)."""
    ns = np.asarray(ns, float)
    p = np.asarray(powers, float)
    for i in range(1, len(ns)):
        if p[i - 1] < target <= p[i]:
            f = (target - p[i - 1]) / (p[i] - p[i - 1])
            return float(np.exp(np.log(ns[i - 1]) + f * (np.log(ns[i]) - np.log(ns[i - 1]))))
    return float("nan")
