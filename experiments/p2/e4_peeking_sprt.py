"""E4: Type I inflation from peeking, Wald's SPRT on batch means, and the SPRT when its design
win rate mu1 is wrong (operating characteristic)."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from _common import load_cfg, parse_args, matchup, quick
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference.bootstrap import draw_seeds
from sol.inference.estimators import load_columns, load_profits, mc_se
from sol.inference.sequential import (peek_z_paths, run_sprt, sprt_operating_characteristic,
                                      type1_by_looks)

EXP = "e4_peeking_sprt"


def main():
    args = parse_args(__doc__)
    cfg = quick(load_cfg(EXP), args, R=200, R_oc=50, n_max=20000, max_batches=300)
    mir = matchup(args.source, "mirror")
    win = matchup(args.source, "win")
    dw = load_columns(args.source, win, ["profit_bb", "profit_allin_adj_bb"])
    rng_peek, _, rng_adj, rng_oc = streams(EXP, 4)
    zc = norm.ppf(1 - cfg["alpha"])
    mu1 = cfg["mu1_bb100"] / 100

    # ---- peeking on the mirror match (true mu = 0 by symmetry; target = pool mean)
    pool = np.ascontiguousarray(load_profits(args.source, mir))
    step = cfg["n_max"] // 100
    Z = peek_z_paths(pool, cfg["R"], cfg["n_max"], step, draw_seeds(rng_peek, cfg["R"]), float(pool.mean()))
    t1 = type1_by_looks(Z, cfg["looks"], cfg["n_max"], step, zc)
    sigma_mirror = float(pool.std(ddof=1))
    peek = pd.DataFrame({"K": list(t1), "typeI": list(t1.values())})
    peek["mc_se"] = [mc_se(p, cfg["R"]) for p in peek.typeI]

    # ---- SPRT designed for mu1 at a range of true win rates (raw profits, sigma = full-pool sd).
    # The headline raw SPRT (Type I at mu=0, power and hands at mu=mu1) is read from these same
    # paths, so the text and the operating-characteristic table report one run.
    raw, adj = dw["profit_bb"].to_numpy(), dw["profit_allin_adj_bb"].to_numpy()
    assert 0 in cfg["oc_mu_bb100"] and cfg["mu1_bb100"] in cfg["oc_mu_bb100"]
    oc_rows = sprt_operating_characteristic(
        raw, [m / 100 for m in cfg["oc_mu_bb100"]], rng_oc, m=cfg["batch_m"], mu1=mu1, alpha=cfg["alpha"],
        beta=cfg["beta"], max_b=cfg["max_batches"], R=cfg["R_oc"])
    oc_stops = {r["mu_true_bb100"]: r.pop("stop_hands") for r in oc_rows}
    oc = pd.DataFrame(oc_rows)
    oc["sprt_reject_mc_se"] = [mc_se(p, cfg["R_oc"]) for p in oc.sprt_reject]

    def oc_at(mu100, col):
        row = oc[np.isclose(oc.mu_true_bb100, mu100)]
        return float(row[col].iloc[0]) if len(row) else float("nan")

    stop_alt = oc_stops[min(oc_stops, key=lambda k: abs(k - cfg["mu1_bb100"]))]
    n_fixed = oc_at(cfg["mu1_bb100"], "fixed_n")
    r = {"typeI": oc_at(0, "sprt_reject"), "power": oc_at(cfg["mu1_bb100"], "sprt_reject"),
         "cap_null": oc_at(0, "sprt_cap"), "cap_alt": oc_at(cfg["mu1_bb100"], "sprt_cap"),
         "mean_hands_null": oc_at(0, "sprt_mean_hands"), "mean_hands_alt": oc_at(cfg["mu1_bb100"], "sprt_mean_hands"),
         "sigma_bb": float(np.std(raw, ddof=1)), "n_fixed": n_fixed, "R": cfg["R_oc"]}
    r["mean_n_ratio"] = r["mean_hands_alt"] / n_fixed

    # ---- all-in adjusted SPRT (null recentred to 0, alternative to mu1)
    kw = dict(m=cfg["batch_m"], mu1=mu1, alpha=cfg["alpha"], beta=cfg["beta"],
              max_b=cfg["max_batches"], R=cfg["R_oc"])
    sp = {"raw": r, "allin_adj": run_sprt(adj, adj, rng_adj, **kw)}
    sp_tab = pd.DataFrame([{"column": k, **{a: b for a, b in v.items() if not a.startswith("stop_")}}
                           for k, v in sp.items()])
    sp_tab["typeI_mc_se"] = [mc_se(p, cfg["R_oc"]) for p in sp_tab.typeI]
    sp_tab["power_mc_se"] = [mc_se(p, cfg["R_oc"]) for p in sp_tab.power]
    stops = pd.DataFrame({"raw": stop_alt, "allin_adj": sp["allin_adj"]["stop_hands_alt"]})

    fig, axes = plotting.new_figure("full", ncols=3, height_ratio=0.4)
    ax = axes[0]
    ax.errorbar(peek.K, peek.typeI, yerr=2 * peek.mc_se, marker="o", ms=3, capsize=2, label="repeated z-test")
    ax.axhline(cfg["alpha"], color="grey", ls="--", lw=0.8)
    ax.plot([1], [sp["raw"]["typeI"]], marker="*", ms=9, color=plotting.PALETTE[1], ls="", label="SPRT")
    ax.set_xscale("log")
    ax.set_xlabel("number of looks K")
    ax.set_ylabel("Type I error")
    ax.legend(fontsize=7)
    ax = axes[1]
    for j, (k, lab) in enumerate((("raw", "raw"), ("allin_adj", "all-in adj."))):
        ax.hist(np.log10(stops[k]), bins=30, alpha=0.6, label=lab, color=plotting.PALETTE[j])
    ax.set_xlabel("log10 hands to decision")
    ax.set_ylabel("paths")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[2]
    ax.errorbar(oc.mu_true_bb100, oc.sprt_reject, yerr=2 * oc.sprt_reject_mc_se, marker="o", ms=3, capsize=2,
                label="SPRT")
    ax.plot(oc.mu_true_bb100, oc.fixed_reject, marker="s", ms=3, label="fixed n")
    ax2 = ax.twinx()
    ax2.plot(oc.mu_true_bb100, oc.sprt_mean_hands / 1000, color="grey", ls=":", lw=1)
    ax2.set_ylabel("SPRT mean hands (1000s)", fontsize=7)
    ax2.grid(False)
    ax.set_xlabel("true win rate (bb/100)")
    ax.set_ylabel("P(declare winner)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(w_pad=0.6)

    k_get = lambda K: float(t1.get(K, t1[max(t1)]))

    metrics = {"e4_typeI_k1": k_get(1), "e4_typeI_k10": k_get(10), "e4_typeI_k100": k_get(100),
               "e4_sprt_typeI": r["typeI"], "e4_sprt_power": r["power"],
               "e4_sprt_mean_n_ratio": r["mean_n_ratio"], "e4_sprt_sigma_bb": r["sigma_bb"],
               "e4_sprt_cap_frac_alt": r["cap_alt"], "e4_sprt_cap_frac_null": r["cap_null"],
               "e4_sprt_cap_frac_max": float(oc.sprt_cap.max()), "e4_sprt_R": cfg["R_oc"],
               "e4_sprt_n_fixed": r["n_fixed"],
               "e4_sprt_raw_mean_hands": r["mean_hands_alt"],
               "e4_sprt_adj_typeI": sp["allin_adj"]["typeI"], "e4_sprt_adj_power": sp["allin_adj"]["power"],
               "e4_sprt_adj_mean_hands": sp["allin_adj"]["mean_hands_alt"],
               "e4_oc_sprt_power_mu2": oc_at(2, "sprt_reject"), "e4_oc_fixed_power_mu2": oc_at(2, "fixed_reject"),
               "e4_oc_sprt_hands_mu2": oc_at(2, "sprt_mean_hands"),
               "e4_oc_sprt_power_mu3p5": oc_at(3.5, "sprt_reject"), "e4_oc_fixed_power_mu3p5": oc_at(3.5, "fixed_reject"),
               "e4_oc_sprt_hands_mu3p5": oc_at(3.5, "sprt_mean_hands"),
               "e4_oc_sprt_power_mu10": oc_at(10, "sprt_reject"), "e4_oc_sprt_hands_mu10": oc_at(10, "sprt_mean_hands"),
               "e4_mc_se_typeI": mc_se(0.05, cfg["R"])}
    finding = (f"Peeking {cfg['looks'][-1]} times inflates Type I error from {metrics['e4_typeI_k1']:.3f} to "
               f"{metrics['e4_typeI_k100']:.3f}. SPRT: Type I {r['typeI']:.3f}, power {r['power']:.2f}, mean "
               f"{r['mean_hands_alt']:,.0f} hands = {r['mean_n_ratio']:.2f}x fixed n. Designed for 5 bb/100 but true "
               f"2 bb/100: SPRT detects {metrics['e4_oc_sprt_power_mu2']:.2f} (fixed n {metrics['e4_oc_fixed_power_mu2']:.2f}).")
    save_result("p2", EXP, metrics, {**cfg, "mirror": mir, "win": win, "sigma_bb": r["sigma_bb"], "sigma_mirror_bb": sigma_mirror},
                figures={"fig_e4_peeking": fig},
                tables={"table_peeking": peek, "table_sprt": sp_tab, "table_sprt_stops": stops, "table_sprt_oc": oc},
                caption=(f"Left: Type I error of a one-sided z-test (alpha=0.05) at K equally spaced looks up to "
                         f"{cfg['n_max']:,} hands on the mirror match (sigma={sigma_mirror:.2f} bb per hand), R={cfg['R']} paths, bars +/-2 MC-SE; star: SPRT. "
                         f"Middle: SPRT hands to decision at a true 5 bb/100 (R={cfg['R_oc']}). Right: probability of "
                         f"declaring a winner when the SPRT (designed for 5 bb/100) and the fixed-n test meet other true "
                         f"win rates (R={cfg['R_oc']}); dotted: SPRT mean hands. Batches of {cfg['batch_m']} hands; "
                         f"SPRT and fixed-n panels use the win pool, sigma={r['sigma_bb']:.2f} bb per hand."),
                finding=finding, source=args.source)
    print(finding)
    print(oc.to_string())


if __name__ == "__main__":
    main()
