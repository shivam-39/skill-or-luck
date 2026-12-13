"""Risk of ruin: Brownian formula and a Numba random-walk simulator."""
import numpy as np
from numba import njit, prange


def ruin_formula(mu, sigma, B):
    """P(ruin) ~ exp(-2 mu B / sigma^2), infinite horizon. mu, sigma bb/hand; B bb."""
    return np.exp(-2.0 * mu * np.asarray(B, float) / sigma**2)


def bankroll_for(p, mu, sigma):
    """Bankroll giving ruin probability p under the formula."""
    return -sigma**2 * np.log(p) / (2.0 * mu)


@njit(parallel=True, cache=True)
def simulate_ruin(pool, B, R, horizon, cutoff, seeds):
    """R random walks started at B, steps resampled from `pool`.

    status: 1 ruined (<= 0), 0 survived by reaching `cutoff` wealth, -1 hit horizon.
    Returns (status[R], steps[R]).
    """
    N = pool.shape[0]
    status = np.empty(R, np.int8)
    steps = np.empty(R, np.int64)
    for r in prange(R):
        np.random.seed(seeds[r])
        w = B
        t = 0
        st = -1
        while t < horizon:
            w += pool[np.random.randint(0, N)]
            t += 1
            if w <= 0.0:
                st = 1
                break
            if w >= cutoff:
                st = 0
                break
        status[r] = st
        steps[r] = t
    return status, steps
