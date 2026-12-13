"""H1: probability judgements vs the Bayesian posterior (Brier score, paired test).

--source synthetic runs the simulated human-like judgement environment (the reported H1 data);
any other source scores real answers from data/human/responses.csv.
"""
import numpy as np
import pandas as pd

from _common import ROOT, load_cfg, parse_args
from sol.common import plotting
from sol.common.results import save_result
from sol.common.rng import streams
from sol.inference import human
from sol.inference.estimators import ground_truth_table

EXP = "h1_human"


def env_params(sim):
    """Resolve the environment's sigma (bb/hand) and tau (bb/100) from the ground truth and E5's population."""
    sigma = sim["sigma_bb"]
    if sigma == "win_pool":
        gt = ground_truth_table().set_index("matchup_id")
        sigma = float(gt.loc[load_cfg("matchups")["ground_truth"]["win"], "sigma_bb"])
    tau = sim["prior_tau_bb100"]
    if tau == "e5_population":
        e5 = load_cfg("e5_bayes_ppv")
        mus, w = np.array(e5["pop_mus_bb100"], float), np.array(e5["pop_weights"], float)
        w = w / w.sum()
        tau = float(np.sqrt(np.sum(w * (mus - np.sum(w * mus)) ** 2)))
    return float(sigma), float(tau)


def main():
    args = parse_args(__doc__)
    cfg = load_cfg(EXP)
    rng_fake, rng_boot = streams(EXP, 2)
    path = ROOT / cfg["responses_csv"]
    if args.source == "synthetic":
        if path.exists() and path.stat().st_size > 0:
            print(f"note: {path} exists but --source synthetic uses the simulated judges")
        sim = cfg["sim"]
        sigma_env, tau_env = env_params(sim)
        df = human.simulate_judges(rng_fake, sim["n_respondents"], sim["n_rounds"], sigma_env,
                                   sim["prior_m0_bb100"] / 100, tau_env / 100,
                                   sim["n_hands"], sim["slope"], sim["noise_sd"])
        df["true_label"] = df["true_label"].astype(int)
        df["brier_human"] = (df.human_prob - df.true_label) ** 2
        df["brier_post"] = (df.posterior_prob - df.true_label) ** 2
    else:
        df = human.load_responses(path)
    t = human.participant_table(df)
    test = human.paired_test(t, cfg["B"], rng_boot)
    oc = human.overconfidence(df)
    bn = human.by_n(df)

    plotting.setup()
    fig, axes = plotting.plt.subplots(2, 1, figsize=(plotting.WIDTH["half"], 4.2))
    ax = axes[0]
    for _, r in t.iterrows():
        ax.plot([0, 1], [r.brier_human, r.brier_post], color="grey", lw=0.6, alpha=0.7)
    ax.scatter(np.zeros(len(t)), t.brier_human, color=plotting.PALETTE[1], s=14, zorder=3)
    ax.scatter(np.ones(len(t)), t.brier_post, color=plotting.PALETTE[0], s=14, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["simulated judge", "posterior"])
    ax.set_ylabel("Brier score per judge")
    ax = axes[1]
    x = np.arange(len(bn))
    ax.bar(x - 0.2, bn.brier_human, 0.4, label="simulated judge", color=plotting.PALETTE[1])
    ax.bar(x + 0.2, bn.brier_post, 0.4, label="posterior", color=plotting.PALETTE[0])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v):,}" for v in bn.n_hands])
    ax.set_xlabel("hands shown N")
    ax.set_ylabel("mean Brier score")
    ax.set_ylim(0, 1.3 * float(max(bn.brier_human.max(), bn.brier_post.max())))
    ax.legend(ncol=2, loc="upper center", fontsize=7)
    fig.tight_layout()

    metrics = {"h1_n_participants": int(df.participant_id.nunique()), "h1_n_rounds": int(len(df)),
               "h1_brier_human": float(df.brier_human.mean()), "h1_brier_posterior": float(df.brier_post.mean()),
               "h1_pvalue": test["pvalue"], "h1_mean_diff": test["mean_diff"],
               "h1_diff_ci_lo": test["ci_lo"], "h1_diff_ci_hi": test["ci_hi"],
               "h1_overconf_human": oc["human"], "h1_overconf_posterior": oc["posterior"]}
    if args.source == "synthetic":
        metrics.update({"h1_judge_slope": float(sim["slope"]), "h1_judge_noise_sd": float(sim["noise_sd"]),
                        "h1_env_sigma_bb": sigma_env, "h1_env_tau_bb100": tau_env})
    finding = (f"{metrics['h1_n_participants']} simulated judges: Brier judge {metrics['h1_brier_human']:.3f} vs "
               f"posterior {metrics['h1_brier_posterior']:.3f}; Wilcoxon p={test['pvalue']:.3g}, mean difference "
               f"{test['mean_diff']:.3f} [{test['ci_lo']:.3f}, {test['ci_hi']:.3f}]. Simulated judgement environment, "
               f"not a human study.")
    save_result("p2", EXP, metrics, {**cfg, "n_participants": metrics["h1_n_participants"]},
                figures={"fig_h1_human": fig},
                tables={"table_participants": t, "table_by_n": bn},
                caption=(f"Top: mean Brier score of each simulated judge and of the Bayesian posterior on the same rounds "
                         f"(lower is better; {metrics['h1_n_participants']} judges, {metrics['h1_n_rounds']} rounds). "
                         f"Bottom: mean Brier score by number of hands shown."),
                finding=finding, source=args.source)
    print(finding)


if __name__ == "__main__":
    main()
