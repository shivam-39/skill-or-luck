"""Problem 13 (E5): what share of 'apparent winners' truly win? Population: 70% break-even (mu=0),
15% winners at +2 bb/100, 15% losers at -2 bb/100. Each plays 5000 hands; apparent winner = z > 1.645."""
import numpy as np
from sol.inference.synthetic import make_synthetic

rng = np.random.default_rng(13)
base = make_synthetic(300_000, 0.0, rng)["profit_bb"].to_numpy()
base = base - base.mean()
mu = rng.choice([0.0, 0.02, -0.02], size=5000, p=[0.7, 0.15, 0.15])
n = 5000
xs = np.array([(base[rng.integers(0, len(base), n)] + m) for m in mu[:2000]])
z = xs.mean(1) / (xs.std(1, ddof=1) / np.sqrt(n))
win = z > 1.645
print(f"apparent winners: {win.sum()}; truly winning: {(mu[:2000][win] > 0).mean():.2f}; base rate {(mu[:2000] > 0).mean():.2f}")
