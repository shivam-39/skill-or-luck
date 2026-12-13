"""Problem 12 (E6): risk of ruin. Simulate 1000 bankroll paths for a player with the synthetic
poker profit distribution with drift 0.3 bb per hand (fast version) and compare with exp(-2 mu B / sigma^2)."""
import numpy as np
from sol.inference.synthetic import make_synthetic
from sol.inference.bootstrap import draw_seeds
from sol.inference.ruin import simulate_ruin, ruin_formula

rng = np.random.default_rng(12)
pool = np.ascontiguousarray(make_synthetic(200_000, 0.3, rng)["profit_bb"].to_numpy())
mu, sigma = pool.mean(), pool.std(ddof=1)
for B in (100.0, 400.0):
    st, _ = simulate_ruin(pool, B, 1000, 200_000, 5000.0, draw_seeds(rng, 1000))
    print(f"B={B:.0f}: simulated {(st == 1).mean():.3f}, formula {ruin_formula(mu, sigma, B):.3f}")
