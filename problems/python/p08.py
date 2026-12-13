"""Problem 8 (E2): CLT 95% interval coverage. For per-hand profits from the synthetic poker model
(heavy tails), estimate coverage of the CLT interval at n = 100 and n = 3000 using 2000 samples each."""
import numpy as np
from sol.inference.synthetic import make_synthetic
from sol.inference.bootstrap import sample_stats, draw_seeds
from scipy.stats import norm

rng = np.random.default_rng(8)
pool = make_synthetic(200_000, 0.05, rng)["profit_bb"].to_numpy()
mu = pool.mean()
for n in (100, 3000):
    m, s = sample_stats(pool, n, draw_seeds(rng, 2000))
    h = norm.ppf(0.975) * s / np.sqrt(n)
    print(f"n={n}: CLT coverage {((m - h <= mu) & (mu <= m + h)).mean():.3f} (nominal 0.95, MC-SE 0.005)")
