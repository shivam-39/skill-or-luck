"""E1: sample size and power. Empirical power of the one-sided z-test vs theory.

Pool = the player under test (win role), recentred to mean 0 and shifted by mu: real heavy-tailed shape,
and the same sigma as E4 and E7.
"""
import numpy as np
import pandas as pd

from _common import load_cfg, parse_args, matchup, quick
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference.bootstrap import draw_seeds, sample_stats
from sol.inference.estimators import load_profits, mc_se
from sol.inference.power import interp_crossing, n_required, power_theory
from scipy.stats import norm

EXP = "e1_power"


def main():
    args = parse_args(__doc__)
    cfg = quick(load_cfg(EXP), args, R=100, n_grid=[1000, 10000, 100000], mu_bb100=[5])
    base_id = matchup(args.source, "win")
    base = load_profits(args.source, base_id)
    base = base - base.mean()                  # exact null pool, then shift by mu
    sigma = float(base.std(ddof=1))
    zc = norm.ppf(1 - cfg["alpha"])
    rngs = streams(EXP, len(cfg["mu_bb100"]) * len(cfg["n_grid"]))

    rows, i = [], 0
    for mu100 in cfg["mu_bb100"]:
        mu = mu100 / 100.0
        for n in cfg["n_grid"]:
            means, sds = sample_stats(base, int(n), draw_seeds(rngs[i], cfg["R"]))
            i += 1
            z = (means + mu) / (sds / np.sqrt(n))      # shift is a constant added to every hand
            p = float((z > zc).mean())
            rows.append({"mu_bb100": mu100, "n": n, "power_emp": p, "mc_se": mc_se(p, cfg["R"]),
                         "power_theory": float(power_theory(mu, sigma, n, cfg["alpha"]))})
    tab = pd.DataFrame(rows)

    summary = []
    for mu100, g in tab.groupby("mu_bb100"):
        summary.append({"mu_bb100": mu100,
                        "n_formula": n_required(mu100 / 100, sigma, cfg["alpha"], cfg["power"]),
                        "n_empirical": interp_crossing(g.n, g.power_emp, cfg["power"])})
    summ = pd.DataFrame(summary)
    s5 = summ[summ.mu_bb100 == 5].iloc[0] if (summ.mu_bb100 == 5).any() else summ.iloc[0]

    plotting.setup()
    fig, ax = plotting.new_figure("full")
    for j, (mu100, g) in enumerate(tab.groupby("mu_bb100")):
        c = plotting.PALETTE[j]
        grid = np.logspace(np.log10(g.n.min()), np.log10(g.n.max()), 200)
        ax.plot(grid, power_theory(mu100 / 100, sigma, grid, cfg["alpha"]), color=c, lw=1.2)
        ax.errorbar(g.n, g.power_emp, yerr=2 * g.mc_se, fmt="o", ms=3, color=c, capsize=2,
                    label=f"{mu100:g} bb/100")
    ax.axhline(cfg["power"], color="grey", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("hands n")
    ax.set_ylabel("power (one-sided z-test, alpha=0.05)")
    ax.legend(title="true win rate")

    metrics = {"e1_n_formula_mu5": float(s5.n_formula), "e1_n_empirical_mu5": float(s5.n_empirical),
               "e1_sigma_bb": sigma}
    finding = (f"At 5 bb/100 (sigma={sigma:.2f} bb/hand) the formula needs {s5.n_formula:,.0f} hands for 80% "
               f"power; simulation crosses 80% at {s5.n_empirical:,.0f}.")
    save_result("p2", EXP, metrics, {**cfg, "base_matchup": base_id},
                figures={"fig_e1_power": fig}, tables={"table_power": tab, "table_n_required": summ},
                caption=(f"Power of the one-sided z-test vs hands n (log scale). Dots: simulation, R={cfg['R']} "
                         f"samples per point, bars = +/-2 MC-SE; lines: Phi(mu sqrt(n)/sigma - z_alpha), "
                         f"sigma={sigma:.2f} bb per hand; win rates in bb/100."),
                finding=finding, source=args.source)
    print(finding)


if __name__ == "__main__":
    main()
