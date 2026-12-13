"""Normal-Normal posterior for a player's true win rate mu (all quantities bb/hand).

    mu ~ N(m0, tau^2),  xbar | mu ~ N(mu, sigma^2 / n)
    mu | xbar ~ N((m0/tau^2 + n xbar/sigma^2) / P, 1/P),  P = 1/tau^2 + n/sigma^2

API for P1's game. `prior` may be given either as (m0, tau) positional/keyword
arguments or as a single `prior=(m0, tau)` tuple / dict {"m0":..,"tau":..}.
"""
import numpy as np
from scipy.stats import norm


def _prior(m0, tau, prior):
    if prior is not None:
        if isinstance(prior, dict):
            return float(prior["m0"]), float(prior["tau"])
        return float(prior[0]), float(prior[1])
    if m0 is None or tau is None:
        raise ValueError("give either (m0, tau) or prior=(m0, tau)")
    return m0, tau


def posterior(xbar, n, sigma, m0=None, tau=None, prior=None):
    """Return (posterior mean, posterior sd) of mu, bb/hand. Vectorized over xbar and n."""
    m0, tau = _prior(m0, tau, prior)
    xbar = np.asarray(xbar, dtype=float)
    n = np.asarray(n, dtype=float)
    prec = 1.0 / tau**2 + n / sigma**2
    mean = (m0 / tau**2 + n * xbar / sigma**2) / prec
    return mean, np.sqrt(1.0 / prec)


def posterior_prob_positive(xbar, n, sigma, m0=None, tau=None, prior=None):
    """P(mu > 0 | data)."""
    mean, sd = posterior(xbar, n, sigma, m0, tau, prior)
    out = norm.cdf(mean / sd)
    return float(out) if np.ndim(out) == 0 else out


def eb_prior(xbars, sigma, n):
    """Method-of-moments empirical-Bayes prior from observed sample means.

    m0_hat = mean(xbar); tau2_hat = max(0, var(xbar) - sigma^2/n). Returns (m0, tau) in bb/hand.
    `sigma` may be a scalar or per-player array; `n` a scalar.
    """
    xbars = np.asarray(xbars, dtype=float)
    sig2 = float(np.mean(np.square(sigma)))
    tau2 = max(0.0, float(np.var(xbars, ddof=1)) - sig2 / n)
    return float(xbars.mean()), float(np.sqrt(tau2))


# ---------------------------------------------------------------------------------------------
# Spike-and-slab prior: mu = 0 with probability pi0 (break-even players), else mu ~ N(m1, tau1^2).
# `se` is each player's standard error of xbar (sd / sqrt(n)), so players may differ in sigma.
# ---------------------------------------------------------------------------------------------

def _spike_slab_parts(xbar, se, pi0, m1, tau1):
    """Log joint densities of (xbar, spike) and (xbar, slab)."""
    log_spike = np.log(pi0) + norm.logpdf(xbar, 0.0, se)
    log_slab = np.log1p(-pi0) + norm.logpdf(xbar, m1, np.sqrt(tau1**2 + se**2))
    return log_spike, log_slab


def spike_slab_fit(xbar, se, pi0=None):
    """Empirical-Bayes fit of (pi0, m1, tau1) by maximum marginal likelihood. Units of xbar.

    If pi0 is given it is held fixed and only the slab (m1, tau1) is fitted.
    """
    from scipy.optimize import minimize

    xbar = np.asarray(xbar, float)
    se = np.broadcast_to(np.asarray(se, float), xbar.shape)
    sd0 = float(np.std(xbar))
    slab0 = [float(np.mean(xbar)), np.log(max(sd0, 1e-6))]
    opts = {"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8}

    if pi0 is not None:
        def nll_slab(th):
            return -np.sum(np.logaddexp(*_spike_slab_parts(xbar, se, pi0, th[0], np.exp(th[1]))))
        th = minimize(nll_slab, x0=slab0, method="Nelder-Mead", options=opts).x
        return {"pi0": float(pi0), "m1": float(th[0]), "tau1": float(np.exp(th[1]))}

    def nll(th):
        p = 1 / (1 + np.exp(-th[0]))
        return -np.sum(np.logaddexp(*_spike_slab_parts(xbar, se, p, th[1], np.exp(th[2]))))

    best = None
    for p0 in (-1.0, 0.0, 1.0):
        r = minimize(nll, x0=[p0] + slab0, method="Nelder-Mead", options=opts)
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    return {"pi0": float(1 / (1 + np.exp(-th[0]))), "m1": float(th[1]), "tau1": float(np.exp(th[2]))}


def spike_slab_prob_positive(xbar, se, pi0, m1, tau1):
    """P(mu > 0 | xbar) under the spike-and-slab prior (the spike at 0 is not 'positive')."""
    xbar = np.asarray(xbar, float)
    se = np.broadcast_to(np.asarray(se, float), xbar.shape)
    log_spike, log_slab = _spike_slab_parts(xbar, se, pi0, m1, tau1)
    w_slab = np.exp(log_slab - np.logaddexp(log_spike, log_slab))
    prec = 1 / tau1**2 + 1 / se**2
    pm = (m1 / tau1**2 + xbar / se**2) / prec
    return w_slab * norm.cdf(pm * np.sqrt(prec))


def discrete_prob_positive(xbar, se, mus, weights):
    """P(mu > 0 | xbar) when the prior is a known discrete distribution (oracle reference)."""
    xbar = np.asarray(xbar, float)[:, None]
    se = np.broadcast_to(np.asarray(se, float), xbar.shape[:1])[:, None]
    with np.errstate(divide="ignore"):
        ll = np.log(np.asarray(weights, float))[None, :] + norm.logpdf(xbar, np.asarray(mus)[None, :], se)
    post = np.exp(ll - ll.max(1, keepdims=True))
    pos = np.asarray(mus) > 0
    return post[:, pos].sum(1) / post.sum(1)


def expected_calibration_error(p, y, bins=10):
    """Count-weighted mean |predicted - observed| over equal-width probability bins."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    err = 0.0
    for k in range(bins):
        s = b == k
        if s.any():
            err += s.sum() * abs(p[s].mean() - y[s].mean())
    return float(err / len(p))
