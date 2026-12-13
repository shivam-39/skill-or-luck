"""Problem 11 (E2): plain vs moving-block bootstrap. Hands are independent, so both give the same
interval width. Compare their 95% CI half-widths with the CLT one on one sample of 5000 hands."""
import numpy as np
from sol.inference.synthetic import make_synthetic
from sol.inference.bootstrap import ci_boot_percentile, ci_block_boot
from sol.inference.estimators import ci_clt

rng = np.random.default_rng(11)
x = make_synthetic(5000, 0.05, rng)["profit_bb"].to_numpy()
for name, (lo, hi) in {"CLT": ci_clt(x), "bootstrap": ci_boot_percentile(x, 0.05, 999, rng),
                       "block bootstrap": ci_block_boot(x, 0.05, 999, None, rng)}.items():
    print(f"{name:16s} half-width {(hi - lo) / 2:.3f} bb/hand")
