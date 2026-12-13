"""Generate ground-truth hands for the bot zoo (every hero vs `ref`).

Sizes (decisions.md): mirror 2M; every hero 500k; the two showcase heroes extended to 2M.
Showcase rule, fixed before looking at data: among heroes at 500k,
  clear    = mu in [5, 15] bb/100, closest to 10  (main showcase)
  marginal = mu in (0, 5)  bb/100, closest to 2.5
Writes data/ground_truth/<matchup>/chunk_*.parquet, ground_truth.csv, VERSION.txt,
data/sample/hands_sample.parquet, data/sample/game_pool.parquet and results/p1/ground_truth.
--from-existing skips simulation and summarizes the chunks already in data/ground_truth
(VERSION.txt is left untouched).
"""
import argparse
import datetime
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

from sol.common.io import GT_DIR, read_hands
from sol.common.results import ROOT, save_result
from sol.common.schema import GT_COLUMNS
from sol.engine.bots import load_zoo
from sol.engine.simulate import chunk_jobs, run_jobs

N_BIG, N_ZOO, CHUNK = 2_000_000, 500_000, 100_000
N_SAMPLE, N_POOL = 200_000, 100_000
VERSION = "v1"


def matchup_stats(mid):
    df = read_hands(mid, columns=["profit_bb", "profit_allin_adj_bb", "allin"])
    x, a = df.profit_bb.values, df.profit_allin_adj_bb.values
    return {"n_hands": len(x), "mu_bb100": 100 * x.mean(), "sigma_bb": x.std(ddof=1),
            "se_mu_bb100": 100 * x.std(ddof=1) / np.sqrt(len(x)),
            "mu_adj_bb100": 100 * a.mean(), "sigma_adj_bb": a.std(ddof=1),
            "skew": stats.skew(x), "excess_kurtosis": stats.kurtosis(x),
            "allin_frac": df.allin.mean()}


def pick(gt, lo, hi, target, closed_lo=True):
    ok = gt[(gt.mu_bb100 >= lo if closed_lo else gt.mu_bb100 > lo) & (gt.mu_bb100 <= hi)]
    assert len(ok), f"no hero with mu in [{lo}, {hi}] bb/100 -- see decisions.md scope rules"
    return ok.loc[(ok.mu_bb100 - target).abs().idxmin(), "matchup_id"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-existing", action="store_true",
                    help="summarize the chunks already in data/ground_truth instead of simulating")
    args = ap.parse_args()
    base = yaml.safe_load((ROOT / "configs/seeds.yaml").read_text())["p1"]["ground_truth"]
    zoo = load_zoo()
    ref = zoo["ref"]
    heroes = ["mirror"] + [n for n in zoo if n not in ("ref", "mirror")]
    plan = {f"{h}_vs_ref": {"hero": h, "seed": base * 1000 + i,
                             "n": N_BIG if h == "mirror" else N_ZOO} for i, h in enumerate(heroes)}

    if args.from_existing:
        version = dict(line.split(": ", 1) for line in (GT_DIR / "VERSION.txt").read_text().splitlines())
        clear, marginal = version["showcase_clear"], version["showcase_marginal"]
        for mid in (clear, marginal):
            plan[mid]["n"] = N_BIG
    else:
        for mid in plan:  # start clean so stale chunks never mix in
            shutil.rmtree(GT_DIR / mid, ignore_errors=True)

        jobs = [j for mid, p in plan.items()
                for j in chunk_jobs(zoo[p["hero"]], ref, mid, p["n"], p["seed"], CHUNK)]
        print(f"phase 1: {len(jobs)} chunks"); run_jobs(jobs)

        pilot = pd.DataFrame([{"matchup_id": m, **matchup_stats(m)} for m in plan if m != "mirror_vs_ref"])
        clear = pick(pilot, 5, 15, 10)
        marginal = pick(pilot, 0, 5, 2.5, closed_lo=False)
        print(f"showcase clear={clear} marginal={marginal}")

        jobs = []
        for mid in (clear, marginal):
            p = plan[mid]
            p["n"] = N_BIG
            jobs += chunk_jobs(zoo[p["hero"]], ref, mid, N_BIG, p["seed"], CHUNK, first_chunk=N_ZOO // CHUNK)
        print(f"phase 2: {len(jobs)} chunks"); run_jobs(jobs)

    gt = pd.DataFrame([{"matchup_id": m, "hero_bot": p["hero"], "villain_bot": "ref",
                        "master_seed": p["seed"], **matchup_stats(m)} for m, p in plan.items()])[GT_COLUMNS]
    gt.to_csv(GT_DIR / "ground_truth.csv", index=False)
    print(gt.round(3).to_string())

    # sanity checks
    mirror = gt.set_index("matchup_id").loc["mirror_vs_ref"]
    mirror_ci = (mirror.mu_bb100 - 1.96 * mirror.se_mu_bb100, mirror.mu_bb100 + 1.96 * mirror.se_mu_bb100)
    show = read_hands(clear)
    adj_p = stats.ttest_1samp(show.profit_bb - show.profit_allin_adj_bb, 0).pvalue

    # committed samples
    show.iloc[:N_SAMPLE].to_parquet(ROOT / "data/sample/hands_sample.parquet", index=False)
    eligible = gt[(gt.matchup_id != "mirror_vs_ref") & (gt.mu_bb100.abs() >= 1)].matchup_id
    pool = pd.concat([read_hands(m, columns=["matchup_id", "hand_id", "profit_bb"], max_hands=N_POOL)
                      for m in eligible], ignore_index=True)
    pool["profit_bb"] = pool.profit_bb.astype("float32")
    pool.to_parquet(ROOT / "data/sample/game_pool.parquet", index=False)

    if not args.from_existing:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip()
        (GT_DIR / "VERSION.txt").write_text(
            f"version: {VERSION}\ndate: {datetime.date.today()}\ngit_commit: {commit}\n"
            f"total_hands: {int(gt.n_hands.sum())}\nmatchups: {len(gt)}\n"
            f"showcase_clear: {clear}\nshowcase_marginal: {marginal}\nmirror: mirror_vs_ref\n")

    # figure: heavy tails of per-hand profit
    x = show.profit_bb.values
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(-100, 100, 201)
    ax.hist(x, bins=bins, color="#4c72b0", alpha=0.8, label="simulated hands")
    grid = np.linspace(-100, 100, 1000)
    ax.plot(grid, len(x) * (bins[1] - bins[0]) * stats.norm.pdf(grid, x.mean(), x.std()),
            color="#dd8452", label=f"normal, same mean and sd ({x.std():.1f} bb)")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("hero profit per hand (bb)")
    ax.set_ylabel("hands (symlog)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    s = gt.set_index("matchup_id").loc[clear]
    heroes_gt = gt[gt.matchup_id != "mirror_vs_ref"]
    z = heroes_gt.mu_bb100 / heroes_gt.se_mu_bb100
    small = heroes_gt[heroes_gt.n_hands == N_ZOO]
    in_game = heroes_gt.matchup_id.isin(set(eligible))
    metrics = {
        "gt_n_matchups": len(gt),
        "gt_hands_total": int(gt.n_hands.sum()),
        "gt_sigma_bb_showcase": float(s.sigma_bb),
        "gt_kurtosis_showcase": float(s.excess_kurtosis),
        "gt_mirror_mu_bb100": float(mirror.mu_bb100),
        "gt_mirror_ci_lo_bb100": float(mirror_ci[0]),
        "gt_mirror_ci_hi_bb100": float(mirror_ci[1]),
        "gt_mirror_ci_contains_0": int(mirror_ci[0] <= 0 <= mirror_ci[1]),
        "gt_mu_showcase_bb100": float(s.mu_bb100),
        "gt_mu_marginal_bb100": float(gt.set_index("matchup_id").loc[marginal].mu_bb100),
        "gt_allin_frac_showcase": float(s.allin_frac),
        "gt_allin_adj_pvalue": float(adj_p),
        "gt_n_winners": int((gt[gt.matchup_id != "mirror_vs_ref"].mu_bb100 > 0).sum()),
        # pool win rates are estimates of each bot's long-run rate; their sampling error:
        "gt_se_showcase_bb100": float(s.se_mu_bb100),
        "gt_se_500k_min_bb100": float(small.se_mu_bb100.min()),
        "gt_se_500k_max_bb100": float(small.se_mu_bb100.max()),
        "gt_n_winners_sig": int((z > 1.96).sum()),
        "gt_n_losers_sig": int((z < -1.96).sum()),
        "gt_n_undetermined": int((z.abs() <= 1.96).sum()),
        "gt_min_abs_z_winners": float(z[z > 0].min()) if (z > 1.96).any() else float("nan"),
        "gt_min_abs_z_game": float(z[in_game].abs().min()),
        "gt_n_game_heroes": int(in_game.sum()),
    }
    undetermined = heroes_gt[z.abs() <= 1.96]
    if len(undetermined) == 1:
        metrics["gt_undetermined_mu_bb100"] = float(undetermined.mu_bb100.iloc[0])
        metrics["gt_undetermined_se_bb100"] = float(undetermined.se_mu_bb100.iloc[0])
    print(metrics)
    save_result(
        "p1", "ground_truth", metrics,
        config={"master_seed_base": base, "n_big": N_BIG, "n_zoo": N_ZOO, "chunk_size": CHUNK,
                "version": VERSION, "showcase_clear": clear, "showcase_marginal": marginal,
                "mirror": "mirror_vs_ref", "game_pool_matchups": list(eligible)},
        figures={"fig_ground_truth": fig},
        tables={"table_ground_truth": gt},
        caption=(f"Per-hand profit of {clear} vs ref ({s.n_hands:,} hands), bb per hand, symlog "
                 f"count axis, with a normal of the same mean and sd. Excess kurtosis "
                 f"{s.excess_kurtosis:.1f}: most hands move a blind or two, rare big pots dominate the variance."),
        finding=(f"{len(gt)} matchups, {int(gt.n_hands.sum()):,} hands; mirror mu = "
                 f"{mirror.mu_bb100:.2f} bb/100 (95% CI {mirror_ci[0]:.2f}..{mirror_ci[1]:.2f}); "
                 f"showcase sigma {s.sigma_bb:.1f} bb/hand, excess kurtosis {s.excess_kurtosis:.1f}."),
        source="ground_truth",
    )


if __name__ == "__main__":  # required: worker processes re-import this file
    main()
