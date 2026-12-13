"""Problem 10 (E4): Type I error when you peek. Under a true win rate of 0, test at alpha=0.05 after
every 1000 hands up to 20000 hands (K looks) and declare a winner at the first rejection."""
import numpy as np
from sol.inference.synthetic import make_synthetic
from sol.inference.bootstrap import draw_seeds
from sol.inference.sequential import peek_z_paths, type1_by_looks

rng = np.random.default_rng(10)
pool = make_synthetic(200_000, 0.0, rng)["profit_bb"].to_numpy()
Z = peek_z_paths(np.ascontiguousarray(pool), 1000, 20_000, 1000, draw_seeds(rng, 1000), pool.mean())
print({K: round(v, 3) for K, v in type1_by_looks(Z, [1, 5, 20], 20_000, 1000, 1.645).items()})
