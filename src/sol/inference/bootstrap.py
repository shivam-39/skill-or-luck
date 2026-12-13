"""Numba resampling kernels and bootstrap CIs.

Randomness: the Python side draws integer seeds from a numpy Generator spawned from the
experiment's SeedSequence; each Numba replicate seeds Numba's own generator from that
integer, so results are reproducible and independent of thread count.
"""
import numpy as np
from numba import njit, prange


def draw_seeds(rng: np.random.Generator, k: int) -> np.ndarray:
    return rng.integers(0, 2**31 - 1, size=k, dtype=np.int64)


@njit(parallel=True, cache=True)
def sample_stats(pool, n, seeds):
    """For each seed: draw n hands with replacement from pool; return (mean, sd) arrays."""
    N = pool.shape[0]
    R = seeds.shape[0]
    means = np.empty(R)
    sds = np.empty(R)
    for r in prange(R):
        np.random.seed(seeds[r])
        s = 0.0
        ss = 0.0
        for _ in range(n):
            v = pool[np.random.randint(0, N)]
            s += v
            ss += v * v
        m = s / n
        means[r] = m
        var = (ss - n * m * m) / (n - 1) if n > 1 else 0.0
        sds[r] = np.sqrt(max(var, 0.0))
    return means, sds


@njit(parallel=True, cache=True)
def boot_means(x, B, seeds):
    """B ordinary-bootstrap means of x (one seed per replicate)."""
    n = x.shape[0]
    out = np.empty(B)
    for b in prange(B):
        np.random.seed(seeds[b])
        s = 0.0
        for _ in range(n):
            s += x[np.random.randint(0, n)]
        out[b] = s / n
    return out


@njit(parallel=True, cache=True)
def block_boot_means(x, B, L, seeds):
    """B moving-block-bootstrap means: blocks of length L from random start positions."""
    n = x.shape[0]
    nblocks = (n + L - 1) // L
    out = np.empty(B)
    for b in prange(B):
        np.random.seed(seeds[b])
        s = 0.0
        cnt = 0
        for _ in range(nblocks):
            start = np.random.randint(0, n - L + 1)
            for j in range(L):
                if cnt < n:
                    s += x[start + j]
                    cnt += 1
        out[b] = s / n
    return out


def ci_boot_percentile(x, alpha, B, rng):
    x = np.ascontiguousarray(x, dtype=np.float64)
    m = boot_means(x, B, draw_seeds(rng, B))
    return tuple(np.quantile(m, [alpha / 2, 1 - alpha / 2]))


def ci_block_boot(x, alpha, B, block_len=None, rng=None):
    x = np.ascontiguousarray(x, dtype=np.float64)
    L = int(block_len or max(1, round(len(x) ** (1 / 3))))
    m = block_boot_means(x, B, L, draw_seeds(rng, B))
    return tuple(np.quantile(m, [alpha / 2, 1 - alpha / 2]))
