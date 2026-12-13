"""Problem 9 (E1): how many hands give 80% power to detect 5 bb/100 (one-sided z, alpha=0.05)?
Compare the formula with a simulation on the synthetic model (zero-mean pool shifted by mu)."""
import numpy as np
from scipy.stats import norm
from sol.inference.synthetic import make_synthetic
from sol.inference.bootstrap import sample_stats, draw_seeds
from sol.inference.power import n_required

rng = np.random.default_rng(9)
base = make_synthetic(200_000, 0.0, rng)["profit_bb"].to_numpy()
base = np.ascontiguousarray(base - base.mean())
sigma, mu = base.std(ddof=1), 0.05
n_f = n_required(mu, sigma)
print(f"sigma={sigma:.2f}; formula n = {n_f:,.0f}")
for n in (int(n_f / 4), int(n_f), int(n_f * 2)):
    m, s = sample_stats(base, n, draw_seeds(rng, 400))
    print(f"n={n:,}: empirical power {((m + mu) / (s / np.sqrt(n)) > norm.ppf(0.95)).mean():.2f}")
