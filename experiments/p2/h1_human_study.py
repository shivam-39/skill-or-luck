"""H1: do people's probability judgements beat the Bayesian posterior? (Brier score, paired test)."""
import numpy as np
import pandas as pd

from _common import ROOT, load_cfg, parse_args
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference import human

EXP = "h1_human"


def main():
    args = parse_args(__doc__)
    cfg = load_cfg(EXP)
    rng_fake, rng_boot = streams(EXP, 2)
    path = ROOT / cfg["responses_csv"]
    if args.source == "synthetic":
        if path.exists() and path.stat().st_size > 0:
            print(f"note: {path} exists but --source synthetic uses simulated participants")
        df = human.fake_responses(rng_fake)
        df["true_label"] = df["true_label"].astype(int)
        df["brier_human"] = (df.human_prob - df.true_label) ** 2
        df["brier_post"] = (df.posterior_prob - df.true_label) ** 2
    else:
        df = human.load_responses(path)
    t = human.participant_table(df)
    test = human.paired_test(t, cfg["B"], rng_boot)
    oc = human.overconfidence(df)
    bn = human.by_n(df)

    fig, axes = plotting.new_figure("full", ncols=2, height_ratio=0.42)
    ax = axes[0]
    for _, r in t.iterrows():
        ax.plot([0, 1], [r.brier_human, r.brier_post], color="grey", lw=0.6, alpha=0.7)
    ax.scatter(np.zeros(len(t)), t.brier_human, color=plotting.PALETTE[1], s=14, zorder=3)
    ax.scatter(np.ones(len(t)), t.brier_post, color=plotting.PALETTE[0], s=14, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["human", "posterior"])
    ax.set_ylabel("Brier score per participant")
    ax = axes[1]
    x = np.arange(len(bn))
    ax.bar(x - 0.2, bn.brier_human, 0.4, label="human", color=plotting.PALETTE[1])
    ax.bar(x + 0.2, bn.brier_post, 0.4, label="posterior", color=plotting.PALETTE[0])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v):,}" for v in bn.n_hands])
    ax.set_xlabel("hands shown N")
    ax.set_ylabel("mean Brier score")
    ax.legend()

    metrics = {"h1_n_participants": int(df.participant_id.nunique()), "h1_n_rounds": int(len(df)),
               "h1_brier_human": float(df.brier_human.mean()), "h1_brier_posterior": float(df.brier_post.mean()),
               "h1_pvalue": test["pvalue"], "h1_mean_diff": test["mean_diff"],
               "h1_diff_ci_lo": test["ci_lo"], "h1_diff_ci_hi": test["ci_hi"],
               "h1_overconf_human": oc["human"], "h1_overconf_posterior": oc["posterior"]}
    finding = (f"{metrics['h1_n_participants']} simulated respondents: Brier human {metrics['h1_brier_human']:.3f} vs "
               f"posterior {metrics['h1_brier_posterior']:.3f}; Wilcoxon p={test['pvalue']:.3g}, mean difference "
               f"{test['mean_diff']:.3f} [{test['ci_lo']:.3f}, {test['ci_hi']:.3f}]. Simulated judges, not a human study.")
    save_result("p2", EXP, metrics, {**cfg, "n_participants": metrics["h1_n_participants"]},
                figures={"fig_h1_human": fig},
                tables={"table_participants": t, "table_by_n": bn},
                caption=(f"Left: per-participant mean Brier score, simulated human-like judge vs Bayesian posterior (lower is better; "
                         f"{metrics['h1_n_participants']} simulated respondents, {metrics['h1_n_rounds']} rounds). "
                         f"Right: mean Brier by number of hands shown."),
                finding=finding, source=args.source)
    print(finding)


if __name__ == "__main__":
    main()
