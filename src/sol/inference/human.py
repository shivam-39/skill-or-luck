"""H1: human probability judgements vs the Bayesian posterior (Brier scores)."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REQUIRED = ["participant_id", "round", "n_hands", "true_label", "human_prob", "posterior_prob"]


def load_responses(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"responses.csv missing columns {missing}")
    df["true_label"] = df["true_label"].astype(int)
    df["brier_human"] = (df["human_prob"] - df["true_label"]) ** 2
    df["brier_post"] = (df["posterior_prob"] - df["true_label"]) ** 2
    return df


def participant_table(df) -> pd.DataFrame:
    g = df.groupby("participant_id")
    t = g[["brier_human", "brier_post"]].mean()
    t["diff"] = t["brier_human"] - t["brier_post"]
    t["n_rounds"] = g.size()
    return t.reset_index()


def paired_test(t, B=5000, rng=None, alpha=0.05):
    """Wilcoxon signed-rank on participant-level differences + bootstrap CI of the mean diff."""
    rng = rng or np.random.default_rng(0)
    d = t["diff"].to_numpy()
    if len(d) < 2 or np.allclose(d, 0):
        p = float("nan")
    else:
        p = float(wilcoxon(d).pvalue)
    boots = rng.choice(d, size=(B, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"pvalue": p, "mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def overconfidence(df):
    return {"human": float((df["human_prob"] - 0.5).abs().mean()),
            "posterior": float((df["posterior_prob"] - 0.5).abs().mean())}


def by_n(df) -> pd.DataFrame:
    return df.groupby("n_hands")[["brier_human", "brier_post"]].mean().reset_index()


def fake_responses(rng, n_participants=12, n_rounds=10, sigma=14.9, m0=0.0, tau=0.0345):
    """Simulated respondents (overconfident, noisy). Per decisions.md (2026-12-13) these are the reported H1 data: no human study was run."""
    from sol.inference.bayes import posterior_prob_positive
    rows = []
    for p in range(n_participants):
        for r in range(n_rounds):
            n = int(rng.choice([1000, 10000, 50000]))
            mu = rng.normal(m0, tau)
            xbar = rng.normal(mu, sigma / np.sqrt(n))
            post = float(posterior_prob_positive(xbar, n, sigma, m0, tau))
            logit = np.log(np.clip(post, 1e-3, 1 - 1e-3) / (1 - np.clip(post, 1e-3, 1 - 1e-3)))
            human = float(1 / (1 + np.exp(-(1.6 * logit + rng.normal(0, 1.0)))))
            rows.append({"participant_id": f"fake{p}", "round": r, "timestamp": "", "matchup_id": "fake",
                         "n_hands": n, "xbar_bb100": xbar * 100, "true_mu_bb100": mu * 100,
                         "true_label": int(mu > 0), "human_prob": human, "posterior_prob": post})
    return pd.DataFrame(rows)
