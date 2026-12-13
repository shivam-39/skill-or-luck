"""E7: how fast can we tell? Hands to a decision at alpha=0.05, 80% power, per method stack.

Stacks: fixed-n t/z-test (raw, all-in adjusted, both reducers), SPRT (raw, both reducers), and a
Bayesian sequential rule with an empirical-Bayes prior (not a frequentist test: error rates reported).
P1's E3 outputs are read-only; never copied by hand.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from _common import ROOT, load_cfg, parse_args, matchup, quick
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference.bootstrap import draw_seeds, sample_stats
from sol.inference.estimators import load_columns, mc_se
from sol.inference.power import n_required
from sol.inference.sequential import _shifted, bayes_seq_paths, calibrate_bayes_threshold, run_sprt

EXP = "e7_combined"


def read_p1_e3():
    """P1's E3 outputs (read-only): metrics, matchup, control-variate c and pilot size."""
    d = ROOT / "results" / "p1" / "e3_variance_reduction"
    out = {"metrics": {}, "config": {}}
    if (d / "metrics.json").exists():
        out["metrics"] = json.loads((d / "metrics.json").read_text())
    if (d / "config.json").exists():
        out["config"] = json.loads((d / "config.json").read_text())
    return out


def fixed_n_rates(null_pool, alt_pool, n, R, mu1, alpha, rng):
    """Empirical Type I and power of the one-sided z-test at sample size n."""
    zc = norm.ppf(1 - alpha)
    null = np.ascontiguousarray(null_pool - null_pool.mean())
    alt = np.ascontiguousarray(alt_pool - alt_pool.mean() + mu1)
    out = []
    for pool in (null, alt):
        m, s = sample_stats(pool, int(n), draw_seeds(rng, R))
        out.append(float((m / (s / np.sqrt(n)) > zc).mean()))
    return out


def main():
    args = parse_args(__doc__)
    cfg = quick(load_cfg(EXP), args, R=60, R_cal=60)
    mu1 = cfg["mu_bb100"] / 100.0
    a, power = cfg["alpha"], cfg["power"]
    win = matchup(args.source, "win")
    cols = ["profit_bb", "profit_allin_adj_bb", "hero_preflop_equity"]
    dw = load_columns(args.source, win, cols)

    # The player under test is recentred to mu = 0 (null) and to mu1 (alternative) in every row.
    # P1's c was estimated on the first `pilot_hands` hands of its E3 matchup; drop those hands so
    # the control-variate column stays unbiased. Otherwise estimate c on our own pilot prefix.
    p1 = read_p1_e3()
    same_matchup = (args.source == "ground_truth" and p1["config"].get("main_matchup") == win
                    and "e3_c_cv" in p1["metrics"])
    if same_matchup:
        c, c_source = float(p1["metrics"]["e3_c_cv"]), "P1 E3 metrics e3_c_cv"
        n_pilot = int(p1["config"].get("pilot_hands", 100_000))
    else:
        n_pilot = 100_000
        pil = dw.iloc[:n_pilot]
        c = float(np.cov(pil.profit_allin_adj_bb, pil.hero_preflop_equity)[0, 1] / pil.hero_preflop_equity.var())
        c_source = "own pilot estimate (first 100k hands)"
    dw = dw.iloc[n_pilot:].reset_index(drop=True)

    data = {"raw": dw.profit_bb.to_numpy(), "allin": dw.profit_allin_adj_bb.to_numpy(),
            "both": (dw.profit_allin_adj_bb - c * (dw.hero_preflop_equity - 0.5)).to_numpy()}
    sig = {k: float(v.std(ddof=1)) for k, v in data.items()}
    sig_source = "win pool (pilot hands removed)"
    if same_matchup:
        for k, key in (("raw", "e3_sigma_raw_bb"), ("allin", "e3_sigma_allin_bb"), ("both", "e3_sigma_both_bb")):
            if key in p1["metrics"]:
                sig[k] = float(p1["metrics"][key])
        sig_source = "P1 E3 metrics"

    rng_fixed, rng_s1, rng_s2, rng_b, rng_cal, rng_bc = streams(EXP, 6)
    R = cfg["R"]
    kw = dict(m=1000, mu1=mu1, alpha=a, beta=1 - power, max_b=1000, R=R)
    rows = []

    def add(stack, n, typeI, pw, kind, note=""):
        rows.append({"stack": stack, "kind": kind, "mean_hands": n, "typeI": typeI,
                     "typeI_mc_se": mc_se(typeI, R), "power": pw, "power_mc_se": mc_se(pw, R), "note": note})

    for key, label in (("raw", "Fixed-n z-test, raw"), ("allin", "Fixed-n, all-in adjusted"),
                       ("both", "Fixed-n, both reducers")):
        n = float(n_required(mu1, sig[key], a, power))
        t1, pw = fixed_n_rates(data[key], data[key], n, R, mu1, a, rng_fixed)
        add(label, n, t1, pw, "fixed")
    s_raw = run_sprt(data["raw"], data["raw"], rng_s1, sigma=sig["raw"], **kw)
    add("SPRT, raw", s_raw["mean_hands_alt"], s_raw["typeI"], s_raw["power"], "sprt",
        f"cap hit {s_raw['cap_alt']:.1%}")
    s_both = run_sprt(data["both"], data["both"], rng_s2, sigma=sig["both"], **kw)
    add("SPRT, both reducers", s_both["mean_hands_alt"], s_both["typeI"], s_both["power"], "sprt",
        f"cap hit {s_both['cap_alt']:.1%}")

    # Bayesian sequential rule on the 'both' column with E5's empirical-Bayes normal prior
    e5 = ROOT / "results" / "p2" / "e5_bayes_ppv" / "metrics.json"
    if e5.exists():
        tau, tau_src = json.loads(e5.read_text())["e5_tau_eb_bb100"] / 100.0, "E5 empirical Bayes"
    else:
        tau, tau_src = cfg["eb_prior_tau_bb100"] / 100.0, "configs/experiments.yaml"
    tau = max(tau, 1e-6)
    m0, sg = cfg["eb_prior_m0_bb"], sig["both"]
    null_b, alt_b = _shifted(data["both"], 0.0), _shifted(data["both"], mu1)

    def bayes_rates(h, rng):
        d0, _ = bayes_seq_paths(null_b, R, 1000, 1000, sg, m0, tau, h, draw_seeds(rng, R))
        d1, n1 = bayes_seq_paths(alt_b, R, 1000, 1000, sg, m0, tau, h, draw_seeds(rng, R))
        return float(n1.mean() * 1000), float((d0 == 1).mean()), float((d1 == 1).mean())

    n_b, t_b, p_b = bayes_rates(cfg["eb_threshold"], rng_b)
    add(f"Bayesian sequential, P>{cfg['eb_threshold']}", n_b, t_b, p_b, "bayes",
        f"prior tau {tau*100:.2f} bb/100 ({tau_src}); naive threshold")
    h_cal, cal_rows = calibrate_bayes_threshold(data["both"], rng_cal, m=1000, max_b=1000, sigma=sg, m0=m0,
                                                tau=tau, alpha=a, R=cfg["R_cal"])
    n_c, t_c, p_c = bayes_rates(h_cal, rng_bc)              # fresh paths, not the calibration ones
    add(f"Bayesian sequential, calibrated P>{h_cal}", n_c, t_c, p_c, "bayes",
        f"threshold chosen on {cfg['R_cal']} separate null paths")
    tab = pd.DataFrame(rows)

    # 'valid' = error control: Type I at most alpha + 2 MC-SE and power at least the target - 2 MC-SE
    # (power above target is allowed). The best valid stack gives the headline number.
    valid = (tab.typeI <= a + 2 * tab.typeI_mc_se) & (tab.power >= power - 2 * tab.power_mc_se)
    tab["valid"] = valid
    n_raw = float(tab.loc[0, "mean_hands"])
    best_row = tab[valid].sort_values("mean_hands").iloc[0]
    n_best = float(best_row.mean_hands)
    # power-matched comparison: raw fixed-n test sized for the power the best stack actually reached
    best_power = min(float(best_row.power), 0.999)
    n_raw_matched = float(n_required(mu1, sig["raw"], a, best_power))

    fig, ax = plotting.new_figure("half", height_ratio=0.95)
    y = np.arange(len(tab))[::-1]
    ax.barh(y, tab.mean_hands, color=[plotting.PALETTE[0] if v else plotting.PALETTE[3] for v in tab.valid])
    for yi, r in zip(y, tab.itertuples()):
        ax.text(r.mean_hands * 1.06, yi, f"a={r.typeI:.2f}\npow={r.power:.2f}", va="center", fontsize=6,
                linespacing=0.9)
    short = (tab["stack"].str.replace("Fixed-n z-test, raw", "Fixed n, raw").str.replace("Fixed-n, ", "Fixed n, ")
             .str.replace("Bayesian sequential, ", "Bayes, ").str.replace("all-in adjusted", "all-in adj.")
             .str.replace(" reducers", ""))
    ax.set_yticks(y)
    ax.set_yticklabels(short, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(tab.mean_hands.min() * 0.5, tab.mean_hands.max() * 6)
    ax.set_xlabel("mean hands to decision")
    fig.tight_layout()

    metrics = {"e7_n_raw_fixed": n_raw, "e7_n_best": n_best, "e7_speedup_x": n_raw / n_best,
               "e7_best_is_sprt_both": int(best_row["stack"] == "SPRT, both reducers"),
               "e7_best_typeI": float(best_row.typeI), "e7_best_power": float(best_row.power),
               "e7_n_raw_matched": n_raw_matched, "e7_speedup_matched_x": n_raw_matched / n_best,
               "e7_typeI_mc_se": mc_se(a, R), "e7_R": R,
               "e7_sprt_raw_typeI": float(tab.loc[3, "typeI"]), "e7_sprt_raw_power": float(tab.loc[3, "power"]),
               "e7_sprt_both_typeI": float(tab.loc[4, "typeI"]), "e7_sprt_both_power": float(tab.loc[4, "power"]),
               "e7_n_fixed_both": float(tab.loc[2, "mean_hands"]), "e7_n_sprt_raw": float(tab.loc[3, "mean_hands"]),
               "e7_n_sprt_both": float(tab.loc[4, "mean_hands"]),
               "e7_n_bayes_seq": n_b, "e7_bayes_seq_typeI": t_b, "e7_bayes_seq_power": p_b,
               "e7_bayes_cal_threshold": float(h_cal), "e7_n_bayes_cal": n_c,
               "e7_bayes_cal_typeI": t_c, "e7_bayes_cal_power": p_c,
               "e7_c_cv": c, "e7_sigma_raw_bb": sig["raw"], "e7_sigma_both_bb": sig["both"]}
    finding = (f"Raw fixed-n test needs {n_raw:,.0f} hands for 5 bb/100; the best valid stack "
               f"({best_row['stack']}, power {best_power:.3f}) needs {n_best:,.0f}: a {n_raw/n_best:.2f}x saving "
               f"({n_raw_matched/n_best:.2f}x against a raw fixed-n test at the same power). Naive Bayesian stopping "
               f"(P>{cfg['eb_threshold']}) needs {n_b:,.0f} hands but has Type I {t_b:.2f}; calibrated to Type I "
               f"{t_c:.2f} (P>{h_cal}) it needs {n_c:,.0f} hands with power {p_c:.2f}.")
    save_result("p2", EXP, metrics, {**cfg, "win": win, "c": c, "c_source": c_source, "prior_tau_bb": tau,
                                      "prior_tau_source": tau_src, "pilot_hands_dropped": n_pilot,
                                      "sigma_bb": sig, "sigma_source": sig_source},
                figures={"fig_e7_combined": fig},
                tables={"table_stacks": tab, "table_bayes_calibration": pd.DataFrame(cal_rows)},
                caption=(f"Mean hands to decision at true win rate 5 bb/100 (alpha=0.05, target power 0.80), per method "
                         f"stack, log scale; R={R} paths per row, labels give estimated Type I (a) and power. "
                         f"Pink = error rates outside nominal. Per-hand sigma in bb."),
                finding=finding, source=args.source)
    print(tab[["stack", "mean_hands", "typeI", "power", "valid"]].to_string())
    print(finding)


if __name__ == "__main__":
    main()
