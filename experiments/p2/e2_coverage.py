"""E2: coverage of 95% CIs (CLT, t, percentile bootstrap, moving-block bootstrap) on heavy-tailed profits.

Target = pool mean, so coverage is measured exactly against the sampled distribution.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist

from _common import load_cfg, parse_args, matchup, quick
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference.bootstrap import (block_boot_means, boot_means, draw_seeds, sample_stats)
from sol.inference.estimators import load_profits, mc_se, skew_kurt

EXP = "e2_coverage"


def main():
    args = parse_args(__doc__)
    cfg = quick(load_cfg(EXP), args, R_fast=200, R_boot=20, B=99, n_grid=[1000, 10000])
    mid = matchup(args.source, "win")
    pool = load_profits(args.source, mid)
    mu = float(pool.mean())
    skew, kurt = skew_kurt(pool)
    a = cfg["alpha"]
    rngs = streams(EXP, 2 * len(cfg["n_grid"]))

    rows = []
    for j, n in enumerate(cfg["n_grid"]):
        n = int(n)
        # CLT and t: only mean and sd of each sample are needed
        means, sds = sample_stats(pool, n, draw_seeds(rngs[2 * j], cfg["R_fast"]))
        se = sds / np.sqrt(n)
        for name, q in (("clt", norm.ppf(1 - a / 2)), ("t", t_dist.ppf(1 - a / 2, n - 1))):
            lo, hi = means - q * se, means + q * se
            rows.append({"method": name, "n": n, "R": cfg["R_fast"],
                         "coverage": float(((lo <= mu) & (mu <= hi)).mean()),
                         "miss_below": float((mu < lo).mean()),   # mu below the interval
                         "miss_above": float((mu > hi).mean())})
        # bootstraps need the actual samples
        rng = rngs[2 * j + 1]
        hits = {"boot": [0, 0, 0], "block": [0, 0, 0]}
        L = max(1, round(n ** (1 / 3)))
        for _ in range(cfg["R_boot"]):
            x = pool[rng.integers(0, len(pool), n)]
            for name, m in (("boot", boot_means(x, cfg["B"], draw_seeds(rng, cfg["B"]))),
                            ("block", block_boot_means(x, cfg["B"], L, draw_seeds(rng, cfg["B"])))):
                lo, hi = np.quantile(m, [a / 2, 1 - a / 2])
                h = hits[name]
                h[0] += lo <= mu <= hi
                h[1] += mu < lo
                h[2] += mu > hi
        for name, h in hits.items():
            R = cfg["R_boot"]
            rows.append({"method": name, "n": n, "R": R, "coverage": h[0] / R,
                         "miss_below": h[1] / R, "miss_above": h[2] / R})
    tab = pd.DataFrame(rows)
    tab["mc_se"] = [mc_se(c, R) for c, R in zip(tab.coverage, tab.R)]

    plotting.setup()
    fig, ax = plotting.new_figure("full")
    for j, (name, g) in enumerate(tab.groupby("method", sort=False)):
        ax.errorbar(g.n, g.coverage, yerr=2 * g.mc_se, marker="o", ms=3, capsize=2, lw=1.2,
                    label={"clt": "CLT", "t": "t", "boot": "bootstrap", "block": "block bootstrap"}[name],
                    color=plotting.PALETTE[j])
    se_fast = mc_se(0.95, cfg["R_fast"])
    ax.axhspan(0.95 - 2 * se_fast, 0.95 + 2 * se_fast, color="grey", alpha=0.2)
    ax.axhline(0.95, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("hands n")
    ax.set_ylabel("coverage of 95% CI")
    ax.legend()

    def cov(method, n):
        r = tab[(tab.method == method) & (tab.n == n)]
        return float(r.coverage.iloc[0]) if len(r) else float("nan")

    n_lo, n_hi = int(cfg["n_grid"][0]), int(cfg["n_grid"][-1])
    metrics = {"e2_cov_clt_1k": cov("clt", n_lo), "e2_cov_t_1k": cov("t", n_lo),
               "e2_cov_boot_1k": cov("boot", n_lo), "e2_cov_block_1k": cov("block", n_lo),
               "e2_cov_clt_100k": cov("clt", n_hi), "e2_cov_boot_100k": cov("boot", n_hi),
               "e2_mc_se": se_fast, "e2_skew": skew, "e2_excess_kurtosis": kurt}
    finding = (f"Profit skew {skew:.2f}, excess kurtosis {kurt:.1f}. At n={n_lo:,} the CLT interval covers "
               f"{metrics['e2_cov_clt_1k']:.3f} and the bootstrap {metrics['e2_cov_boot_1k']:.3f}; at n={n_hi:,} "
               f"CLT {metrics['e2_cov_clt_100k']:.3f}. Block bootstrap tracks the plain bootstrap "
               f"(hands are independent).")
    save_result("p2", EXP, metrics, {**cfg, "matchup": mid},
                figures={"fig_e2_coverage": fig}, tables={"table_coverage": tab},
                caption=(f"Coverage of nominal 95% intervals vs n (log scale). CLT/t: R={cfg['R_fast']}, "
                         f"bootstraps: R={cfg['R_boot']}, B={cfg['B']}; bars = +/-2 MC-SE, band = 95% +/- 2 "
                         f"MC-SE at R={cfg['R_fast']}. Per-hand profit in bb; skew {skew:.2f}."),
                finding=finding, source=args.source)
    print(finding)


if __name__ == "__main__":
    main()
