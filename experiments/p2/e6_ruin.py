"""E6: risk of ruin. Simulated random walks vs the Brownian formula exp(-2 mu B / sigma^2)."""
import numpy as np
import pandas as pd

from _common import load_cfg, parse_args, matchup, quick
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference.bootstrap import draw_seeds
from sol.inference.estimators import load_profits, mc_se
from sol.inference.ruin import bankroll_for, ruin_formula, simulate_ruin

EXP = "e6_ruin"


def main():
    args = parse_args(__doc__)
    cfg = quick(load_cfg(EXP), args, R=100, horizon=200000, bankrolls_bb=[100, 1000])
    mid = matchup(args.source, "win")
    pool = np.ascontiguousarray(load_profits(args.source, mid))
    mu, sigma = float(pool.mean()), float(pool.std(ddof=1))
    b5 = float(bankroll_for(cfg["target_ruin"], mu, sigma))
    cutoff = cfg["cutoff_mult"] * float(bankroll_for(0.001, mu, sigma))
    grid = list(cfg["bankrolls_bb"]) + [b5]
    rngs = streams(EXP, len(grid))

    rows = []
    for rng, B in zip(rngs, grid):
        st, steps = simulate_ruin(pool, float(B), cfg["R"], cfg["horizon"], max(cutoff, 2 * B),
                                  draw_seeds(rng, cfg["R"]))
        p = float((st == 1).mean())
        rows.append({"B_bb": B, "is_5pct_bankroll": B == b5, "ruin_sim": p, "mc_se": mc_se(p, cfg["R"]),
                     "ruin_formula": float(ruin_formula(mu, sigma, B)),
                     "frac_safe": float((st == 0).mean()), "frac_horizon_capped": float((st == -1).mean()),
                     "mean_steps": float(steps.mean())})
    tab = pd.DataFrame(rows)
    main_tab = tab[~tab.is_5pct_bankroll]

    plotting.setup()
    fig, ax = plotting.new_figure("half", height_ratio=0.85)
    g = np.linspace(main_tab.B_bb.min(), main_tab.B_bb.max(), 200)
    ax.plot(g, ruin_formula(mu, sigma, g), label="formula", color=plotting.PALETTE[1])
    ax.errorbar(main_tab.B_bb, main_tab.ruin_sim.clip(lower=1e-4), yerr=2 * main_tab.mc_se, fmt="o", ms=3,
                capsize=2, label="simulation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("bankroll B (bb)")
    ax.set_ylabel("ruin probability")
    ax.legend()

    def sim_at(B):
        r = main_tab[main_tab.B_bb == B]
        return float(r.ruin_sim.iloc[0]) if len(r) else float("nan")

    r5 = tab[tab.is_5pct_bankroll].iloc[0]
    metrics = {"e6_ruin_sim_B1000": sim_at(1000),
               "e6_ruin_formula_B1000": float(ruin_formula(mu, sigma, 1000)),
               "e6_bankroll_5pct_bb": b5, "e6_sim_ruin_at_5pct_bankroll": float(r5.ruin_sim),
               "e6_horizon_capped_max_frac": float(tab.frac_horizon_capped.max()),
               "e6_mu_bb100": mu * 100, "e6_sigma_bb": sigma}
    finding = (f"At B=1000 bb: simulated ruin {metrics['e6_ruin_sim_B1000']:.3f} vs formula "
               f"{metrics['e6_ruin_formula_B1000']:.3f}; 5% ruin needs {b5:,.0f} bb by formula (simulated "
               f"{r5.ruin_sim:.3f}). Horizon-capped paths at most {metrics['e6_horizon_capped_max_frac']:.1%}.")
    save_result("p2", EXP, metrics, {**cfg, "matchup": mid, "cutoff_bb": cutoff},
                figures={"fig_e6_ruin": fig}, tables={"table_ruin": tab},
                caption=(f"Ruin probability vs bankroll (bb) for a player with mu={mu*100:.1f} bb/100, sigma="
                         f"{sigma:.1f} bb per hand. Dots: R={cfg['R']} resampled paths each, bars +/-2 MC-SE; "
                         f"line: exp(-2 mu B / sigma^2)."),
                finding=finding, source=args.source)
    print(finding)


if __name__ == "__main__":
    main()
