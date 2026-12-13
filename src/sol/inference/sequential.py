"""Peeking (repeated significance tests) and sequential tests on batch means."""
from math import erf, sqrt

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def peek_z_paths(pool, R, n_max, step, seeds, mu0):
    """R paths of n_max hands; return z-statistics at every `step` hands, shape (R, n_max//step).

    z_j = (mean_j - mu0) / (s_j / sqrt(n_j)) using the running sample sd.
    """
    N = pool.shape[0]
    L = n_max // step
    Z = np.empty((R, L))
    for r in prange(R):
        np.random.seed(seeds[r])
        s = 0.0
        ss = 0.0
        t = 0
        for j in range(L):
            for _ in range(step):
                v = pool[np.random.randint(0, N)]
                s += v
                ss += v * v
            t += step
            m = s / t
            var = (ss - t * m * m) / (t - 1)
            Z[r, j] = (m - mu0) / np.sqrt(max(var, 1e-12) / t)
    return Z


def type1_by_looks(Z, looks, n_max, step, z_crit):
    """Fraction of paths that ever reject, for K equally spaced looks. Returns {K: rate}."""
    L = Z.shape[1]
    out = {}
    for K in looks:
        idx = np.array([int(round(L * (j + 1) / K)) - 1 for j in range(K)])
        out[K] = float((Z[:, idx] > z_crit).any(axis=1).mean())
    return out


def sprt_bounds(alpha, beta):
    """Wald thresholds on the log-likelihood ratio: (A accept H1, Bb accept H0)."""
    return np.log((1 - beta) / alpha), np.log(beta / (1 - alpha))


@njit(parallel=True, cache=True)
def sprt_paths(pool, R, m, max_b, mu0, mu1, sigma_m, A, Bb, seeds):
    """SPRT on batch means of m hands, H0: mu=mu0 vs H1: mu=mu1.

    LLR increment per batch = (d/sigma_m^2) * (b - (mu0 + mu1)/2), d = mu1 - mu0.
    decision: 1 accept H1, 0 accept H0, -1 cap hit. Returns (decision, batches_used).
    """
    N = pool.shape[0]
    dec = np.empty(R, np.int8)
    nb = np.empty(R, np.int64)
    d = mu1 - mu0
    mid = 0.5 * (mu0 + mu1)
    for r in prange(R):
        np.random.seed(seeds[r])
        llr = 0.0
        out = -1
        k = 0
        while k < max_b:
            s = 0.0
            for _ in range(m):
                s += pool[np.random.randint(0, N)]
            k += 1
            llr += (d / (sigma_m * sigma_m)) * (s / m - mid)
            if llr >= A:
                out = 1
                break
            if llr <= Bb:
                out = 0
                break
        dec[r] = out
        nb[r] = k
    return dec, nb


@njit(parallel=True, cache=True)
def bayes_seq_paths(pool, R, m, max_b, sigma, m0, tau, hi, seeds):
    """Bayesian sequential rule: stop when P(mu>0|data) > hi (declare winner) or < 1-hi.

    Uses the Normal-Normal posterior on the running mean of all hands so far.
    decision: 1 winner, 0 loser, -1 cap. Returns (decision, batches_used).
    """
    N = pool.shape[0]
    dec = np.empty(R, np.int8)
    nb = np.empty(R, np.int64)
    for r in prange(R):
        np.random.seed(seeds[r])
        tot = 0.0
        out = -1
        k = 0
        while k < max_b:
            s = 0.0
            for _ in range(m):
                s += pool[np.random.randint(0, N)]
            tot += s
            k += 1
            n = k * m
            prec = 1.0 / (tau * tau) + n / (sigma * sigma)
            pm = (m0 / (tau * tau) + tot / (sigma * sigma)) / prec
            z = pm / sqrt(1.0 / prec)
            p = 0.5 * (1.0 + erf(z / sqrt(2.0)))
            if p > hi:
                out = 1
                break
            if p < 1.0 - hi:
                out = 0
                break
        dec[r] = out
        nb[r] = k
    return dec, nb


def _shifted(pool, mu):
    """Pool recentred to mean exactly mu (keeps the real shape)."""
    return np.ascontiguousarray(pool - pool.mean() + mu)


def run_sprt(null_pool, alt_pool, rng, *, m, mu1, alpha, beta, max_b, R, sigma=None):
    """Run the SPRT under the null and under the alternative; return a dict of summaries.

    Both pools are recentred: null to mean 0, alternative to exactly mu1 (pool sampling error
    would otherwise change the true effect). sigma (bb/hand) defaults to the sd of the alternative
    pool, i.e. of the player under test; a known-sigma SPRT on batch means, approx normal by the CLT.
    """
    from sol.inference.bootstrap import draw_seeds
    from sol.inference.power import n_required

    null_pool, alt_pool = _shifted(null_pool, 0.0), _shifted(alt_pool, mu1)
    sigma = float(alt_pool.std(ddof=1)) if sigma is None else float(sigma)
    sigma_m = sigma / np.sqrt(m)
    A, Bb = sprt_bounds(alpha, beta)
    d0, n0 = sprt_paths(null_pool, R, m, max_b, 0.0, mu1, sigma_m, A, Bb, draw_seeds(rng, R))
    d1, n1 = sprt_paths(alt_pool, R, m, max_b, 0.0, mu1, sigma_m, A, Bb, draw_seeds(rng, R))
    n_fixed = float(n_required(mu1, sigma, alpha, 1 - beta))
    return {
        "sigma_bb": sigma, "n_fixed": n_fixed,
        "typeI": float((d0 == 1).mean()), "cap_null": float((d0 == -1).mean()),
        "power": float((d1 == 1).mean()), "cap_alt": float((d1 == -1).mean()),
        "mean_hands_null": float(n0.mean() * m), "mean_hands_alt": float(n1.mean() * m),
        "mean_n_ratio": float(n1.mean() * m / n_fixed),
        "R": R, "stop_hands_alt": (n1 * m), "stop_hands_null": (n0 * m),
    }


def sprt_operating_characteristic(pool, mus_true, rng, *, m, mu1, alpha, beta, max_b, R, sigma=None):
    """SPRT designed for mu1, run when the true win rate is each value in mus_true.

    Also reports the fixed-n z-test designed for mu1 (n = n_required(mu1)) at the same true mu,
    by its theoretical power. Returns a list of dict rows; 'stop_hands' holds each path's hands used.
    """
    from sol.inference.bootstrap import draw_seeds
    from sol.inference.power import n_required, power_theory

    sigma = float(np.std(pool, ddof=1)) if sigma is None else float(sigma)
    sigma_m = sigma / np.sqrt(m)
    A, Bb = sprt_bounds(alpha, beta)
    n_fixed = float(n_required(mu1, sigma, alpha, 1 - beta))
    rows = []
    for mu in mus_true:
        d, nb = sprt_paths(_shifted(pool, mu), R, m, max_b, 0.0, mu1, sigma_m, A, Bb, draw_seeds(rng, R))
        rows.append({"mu_true_bb100": mu * 100, "sprt_reject": float((d == 1).mean()),
                     "sprt_accept_h0": float((d == 0).mean()), "sprt_cap": float((d == -1).mean()),
                     "sprt_mean_hands": float(nb.mean() * m), "fixed_n": n_fixed,
                     "fixed_reject": float(power_theory(mu, sigma, n_fixed, alpha)) if mu != 0 else alpha,
                     "stop_hands": nb * m})
    return rows


def calibrate_bayes_threshold(null_pool, rng, *, m, max_b, sigma, m0, tau, alpha, R,
                              grid=(0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995)):
    """Smallest posterior threshold whose 'declare winner' rate under mu = 0 is <= alpha.

    Simulated on the null pool (recentred to 0). Returns (threshold, table rows).
    """
    from sol.inference.bootstrap import draw_seeds

    pool = _shifted(null_pool, 0.0)
    rows, chosen = [], None
    for h in grid:
        d, nb = bayes_seq_paths(pool, R, m, max_b, sigma, m0, tau, h, draw_seeds(rng, R))
        t1 = float((d == 1).mean())
        rows.append({"threshold": h, "typeI": t1, "mean_hands_null": float(nb.mean() * m)})
        if chosen is None and t1 <= alpha:
            chosen = h
    return (chosen if chosen is not None else grid[-1]), rows
