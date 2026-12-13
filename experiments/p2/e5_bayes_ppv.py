"""E5: how many 'apparent winners' truly win, and which prior gives calibrated P(mu > 0).

Population with controlled truth: each player's true win rate is drawn from a stated discrete
distribution with an exact mass at 0; their hands come from a real zoo matchup (ground truth) or the
synthetic pool, recentred and shifted to that win rate. Priors compared: normal (method-of-moments
empirical Bayes), spike-and-slab (maximum-likelihood empirical Bayes) and the true discrete prior.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from _common import load_cfg, parse_args, quick
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference.bayes import (discrete_prob_positive, eb_prior, expected_calibration_error,
                                 posterior_prob_positive, spike_slab_fit, spike_slab_prob_positive)
from sol.inference.bootstrap import draw_seeds, sample_stats
from sol.inference.estimators import ground_truth_table, load_profits, mc_se
from sol.inference.synthetic import make_synthetic

EXP = "e5_bayes_ppv"


def load_shapes(source, cfg, rng):
    """Zero-mean per-hand profit pools ('playing styles'). Returns (names, list of arrays)."""
    if source == "synthetic":
        p = make_synthetic(cfg["pop_pool_n"], 0.0, rng)["profit_bb"].to_numpy()
        return ["synthetic"], [np.ascontiguousarray(p - p.mean())]
    names = list(ground_truth_table().matchup_id)
    pools = []
    for mid in names:
        p = load_profits("ground_truth", mid)
        pools.append(np.ascontiguousarray(p - p.mean()))
    return names, pools


def reliability(p, y, bins=10):
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    rows = []
    for k in range(bins):
        s = b == k
        if s.any():
            f = float(y[s].mean())
            rows.append({"bin": k, "mean_pred": float(p[s].mean()), "frac_true_winner": f,
                         "count": int(s.sum()), "mc_se": mc_se(f, int(s.sum()))})
    return rows


def main():
    args = parse_args(__doc__)
    cfg = quick(load_cfg(EXP), args, n_players=3000, n_grid=[1000, 10000, 100000], calib_n=10000)
    rngs = streams(EXP, 3 + len(cfg["n_grid"]))
    shape_names, shapes = load_shapes(args.source, cfg, rngs[0])

    mus = np.array(cfg["pop_mus_bb100"], float) / 100.0
    w = np.array(cfg["pop_weights"], float)
    w = w / w.sum()
    m0_true = float(np.sum(w * mus))
    tau_true = float(np.sqrt(np.sum(w * (mus - m0_true) ** 2)))
    pi0_true = float(w[mus == 0].sum())

    N = cfg["n_players"]
    mu_i = mus[rngs[1].choice(len(mus), size=N, p=w)]
    shape_i = rngs[2].integers(0, len(shapes), size=N)
    true_win = mu_i > 0
    zc = norm.ppf(1 - cfg["alpha"])

    rows, cal_rows = [], []
    for j, n in enumerate(cfg["n_grid"]):
        n = int(n)
        xbar = np.empty(N)
        sd = np.empty(N)
        for k, pool in enumerate(shapes):
            idx = np.where(shape_i == k)[0]
            if len(idx):
                m, s = sample_stats(pool, n, draw_seeds(rngs[3 + j], len(idx)))
                xbar[idx], sd[idx] = m + mu_i[idx], s
        se = sd / np.sqrt(n)
        app = xbar / se > zc
        ppv = float(true_win[app].mean()) if app.any() else float("nan")
        sens = float(app[true_win].mean())

        m0_eb, tau_eb = eb_prior(xbar, sd, n)
        ss = spike_slab_fit(xbar, se)
        ss_fix = spike_slab_fit(xbar, se, pi0=pi0_true)   # diagnostic: true pi0, fitted normal slab
        probs = {"normal_eb": posterior_prob_positive(xbar, n, sd, m0_eb, max(tau_eb, 1e-9)),
                 "spike_slab_eb": spike_slab_prob_positive(xbar, se, ss["pi0"], ss["m1"], ss["tau1"]),
                 "spike_slab_true_pi0": spike_slab_prob_positive(xbar, se, pi0_true, ss_fix["m1"], ss_fix["tau1"]),
                 "oracle": discrete_prob_positive(xbar, se, mus, w)}
        ece = {k: expected_calibration_error(p, true_win) for k, p in probs.items()}
        brier = {k: float(np.mean((p - true_win) ** 2)) for k, p in probs.items()}
        rows.append({"n": n, "n_apparent": int(app.sum()), "ppv": ppv,
                     "ppv_mc_se": mc_se(ppv, max(int(app.sum()), 1)) if app.any() else float("nan"),
                     "sensitivity": sens, "sens_mc_se": mc_se(sens, int(true_win.sum())),
                     "m0_eb_bb100": m0_eb * 100, "tau_eb_bb100": tau_eb * 100,
                     "pi0_ss": ss["pi0"], "m1_ss_bb100": ss["m1"] * 100, "tau1_ss_bb100": ss["tau1"] * 100,
                     **{f"ece_{k}": v for k, v in ece.items()}, **{f"brier_{k}": v for k, v in brier.items()}})
        if n == cfg["calib_n"]:
            for k, p in probs.items():
                if k == "spike_slab_true_pi0":
                    continue
                cal_rows += [{"prior": k, **r} for r in reliability(p, true_win)]
    tab = pd.DataFrame(rows)
    cal = pd.DataFrame(cal_rows)

    plotting.setup()
    fig, axes = plotting.new_figure("full", ncols=2, height_ratio=0.42)
    ax = axes[0]
    ax.errorbar(tab.n, tab.ppv, yerr=2 * tab.ppv_mc_se, marker="o", ms=3, capsize=2, label="PPV")
    ax.errorbar(tab.n, tab.sensitivity, yerr=2 * tab.sens_mc_se, marker="s", ms=3, capsize=2, label="sensitivity")
    ax.axhline(float(true_win.mean()), color="grey", ls="--", lw=0.8, label="base rate")
    ax.set_xscale("log")
    ax.set_xlabel("hands n")
    ax.set_ylabel("share")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
    labels = {"normal_eb": "normal prior (EB)", "spike_slab_eb": "spike-and-slab (EB)", "oracle": "true prior"}
    for j, k in enumerate(("normal_eb", "spike_slab_eb", "oracle")):
        g = cal[cal.prior == k]
        ax.errorbar(g.mean_pred, g.frac_true_winner, yerr=2 * g.mc_se, marker="o", ms=3, capsize=2,
                    label=labels[k], color=plotting.PALETTE[j + 2] if j < 2 else plotting.PALETTE[7],
                    ls="-" if j < 2 else ":")
    ax.set_xlabel("posterior P(mu > 0)")
    ax.set_ylabel("fraction truly mu > 0")
    ax.legend(fontsize=7)

    def at(n, col):
        r = tab[tab.n == n]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    cn = cfg["calib_n"]
    metrics = {"e5_ppv_n10k": at(10000, "ppv"), "e5_ppv_n100k": at(100000, "ppv"),
               "e5_tau_true_bb100": tau_true * 100, "e5_tau_eb_bb100": at(cn, "tau_eb_bb100"),
               "e5_m0_true_bb100": m0_true * 100, "e5_base_rate_winner": float(true_win.mean()),
               "e5_sens_n10k": at(10000, "sensitivity"), "e5_sens_n100k": at(100000, "sensitivity"),
               "e5_pi0_true": pi0_true, "e5_pi0_eb": at(cn, "pi0_ss"),
               "e5_ece_normal": at(cn, "ece_normal_eb"), "e5_ece_spike": at(cn, "ece_spike_slab_eb"),
               "e5_ece_oracle": at(cn, "ece_oracle"),
               "e5_brier_normal": at(cn, "brier_normal_eb"), "e5_brier_spike": at(cn, "brier_spike_slab_eb"),
               "e5_brier_oracle": at(cn, "brier_oracle"),
               # spike-and-slab across the whole n grid (not just n = calib_n)
               "e5_ece_spike_min": float(tab.ece_spike_slab_eb.min()),
               "e5_ece_spike_max": float(tab.ece_spike_slab_eb.max()),
               "e5_ece_spike_n1k": at(1000, "ece_spike_slab_eb"), "e5_ece_normal_n1k": at(1000, "ece_normal_eb"),
               "e5_ece_spike_large_min": float(tab[tab.n >= cn].ece_spike_slab_eb.min()),
               "e5_ece_spike_large_max": float(tab[tab.n >= cn].ece_spike_slab_eb.max()),
               "e5_ece_normal_min": float(tab.ece_normal_eb.min()), "e5_ece_normal_max": float(tab.ece_normal_eb.max()),
               "e5_pi0_eb_min": float(tab.pi0_ss.min()), "e5_pi0_eb_max": float(tab.pi0_ss.max()),
               "e5_pi0_eb_n1k": at(1000, "pi0_ss"), "e5_pi0_eb_n3k": at(3000, "pi0_ss"),
               "e5_ece_spike_truepi0": at(cn, "ece_spike_slab_true_pi0"),
               "e5_ece_spike_truepi0_large_min": float(tab[tab.n >= cn].ece_spike_slab_true_pi0.min()),
               "e5_ece_spike_truepi0_large_max": float(tab[tab.n >= cn].ece_spike_slab_true_pi0.max())}
    finding = (f"{metrics['e5_ppv_n10k']:.2f} of apparent winners at n=10k truly win ({metrics['e5_ppv_n100k']:.2f} at "
               f"100k; base rate {metrics['e5_base_rate_winner']:.2f}). At n={cn:,} calibration error: normal EB prior "
               f"{metrics['e5_ece_normal']:.3f}, spike-and-slab EB {metrics['e5_ece_spike']:.3f}, true prior "
               f"{metrics['e5_ece_oracle']:.3f}; EB break-even share {metrics['e5_pi0_eb']:.2f} vs true {pi0_true:.2f}.")
    save_result("p2", EXP, metrics,
                {**cfg, "shapes": shape_names, "m0_true_bb": m0_true, "tau_true_bb": tau_true, "pi0_true": pi0_true},
                figures={"fig_e5_ppv": fig}, tables={"table_ppv": tab, "table_calibration": cal},
                caption=(f"Left: share of apparent winners (one-sided z-test, alpha=0.05) who truly win (PPV) and share of "
                         f"true winners detected, vs n; {N:,} simulated players whose true win rates come from a known "
                         f"distribution ({pi0_true:.0%} exactly break-even) and whose hands come from "
                         f"{len(shapes)} real playing styles; bars +/-2 MC-SE. Right: reliability of P(mu>0) at n={cn:,} "
                         f"under three priors."),
                finding=finding, source=args.source)
    print(finding)
    print(tab[["n", "ppv", "sensitivity", "tau_eb_bb100", "pi0_ss", "ece_normal_eb", "ece_spike_slab_eb", "ece_oracle"]].to_string())


if __name__ == "__main__":
    main()
