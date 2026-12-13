"""Skill or Luck? -- guess whether a player is a long-run winner from their profit curve.
Each answer is appended to data/human/responses.csv (override with SOL_RESPONSES)."""
import datetime
import os
import pathlib
import uuid

import numpy as np
import pandas as pd
import streamlit as st
from sol.inference.bayes import posterior_prob_positive

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESPONSES = pathlib.Path(os.environ.get("SOL_RESPONSES", ROOT / "data/human/responses.csv"))
N_ROUNDS, N_CHOICES = 10, (1_000, 10_000, 50_000)


@st.cache_data
def load_pool():
    pool = pd.read_parquet(ROOT / "data/sample/game_pool.parquet")
    gt = pd.read_csv(ROOT / "data/ground_truth/ground_truth.csv").set_index("matchup_id")
    blocks = {m: g.sort_values("hand_id").profit_bb.to_numpy(np.float64) for m, g in pool.groupby("matchup_id")}
    true_mu = gt.loc[list(blocks), "mu_bb100"] / 100  # bb per hand
    prior = (float(true_mu.mean()), float(true_mu.std()))  # the population the game draws from
    return blocks, true_mu.to_dict(), prior


def new_round(blocks, rng):
    m = str(rng.choice(sorted(blocks)))
    n = int(rng.choice(N_CHOICES))
    start = int(rng.integers(0, len(blocks[m]) - n + 1))
    return {"matchup_id": m, "n": n, "x": blocks[m][start:start + n]}


def profit_chart(x):
    cum = np.concatenate([[0], np.cumsum(x)])
    idx = np.unique(np.linspace(0, len(x), 1_500).astype(int))
    curve = pd.DataFrame({"hands played": idx, "cumulative profit (bb)": cum[idx]})
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": curve},
            "xAxis": {"type": "value", "name": "hands played"},
            "yAxis": {"type": "value", "name": "cumulative profit (bb)"},
            "series": [{
                "type": "line",
                "showSymbol": False,
                "encode": {"x": "hands played", "y": "cumulative profit (bb)"},
                "markLine": {"symbol": "none", "data": [{"yAxis": 0}]},
            }],
        },
        width="stretch",
        height=360,
        alt="Cumulative profit in big blinds. Judge whether this player is a long-run winner.",
    )


st.caption("Each answer is stored anonymously for the class project.")
ss = st.session_state
if "pid" not in ss:
    ss.pid, ss.round, ss.stage, ss.current, ss.scores = uuid.uuid4().hex[:8], 0, "guess", None, []
    ss.rng = np.random.default_rng()

if not st.checkbox("I agree that my anonymous answers are stored for a class project.", key="consent"):
    st.info("No names are collected.", title="Tick the box to start", icon=":material/info:")
    st.stop()

blocks, true_mu, prior = load_pool()

if ss.round >= N_ROUNDS:
    s = pd.DataFrame(ss.scores)
    st.subheader("Final score (lower Brier score is better)")
    c1, c2 = st.columns(2)
    c1.metric("You", f"{s.brier_human.mean():.3f}", border=True, height="stretch")
    c2.metric("Bayesian posterior", f"{s.brier_posterior.mean():.3f}", border=True, height="stretch")
    st.dataframe(
        s, hide_index=True,
        alt="Each round's guess, the posterior probability, and both Brier scores. Lower is better.",
    )
    if st.button("Play again", icon=":material/refresh:"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()
    st.stop()

if ss.current is None:
    ss.current = new_round(blocks, ss.rng)
cur = ss.current
st.caption(f"Round {ss.round + 1} of {N_ROUNDS} · participant {ss.pid}")
st.markdown(f"Here are **{cur['n']:,} hands** played by one player. Profit is in big blinds (bb).")
profit_chart(cur["x"])

if ss.stage == "guess":
    p = st.slider("How likely is it that this is a long-run winning player (true win rate > 0)?",
                  0, 100, 50, format="%d%%", key=f"guess_{ss.round}")
    if st.button("Submit", type="primary", icon=":material/check:"):
        mu = true_mu[cur["matchup_id"]]
        x = cur["x"]
        xbar = x.mean()
        post = posterior_prob_positive(xbar, len(x), x.std(ddof=1), prior=prior)
        label = int(mu > 0)
        row = {"participant_id": ss.pid, "round": ss.round + 1,
               "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
               "matchup_id": cur["matchup_id"], "n_hands": cur["n"], "xbar_bb100": 100 * xbar,
               "true_mu_bb100": 100 * mu, "true_label": label, "human_prob": p / 100, "posterior_prob": post}
        RESPONSES.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(RESPONSES, mode="a", header=not RESPONSES.exists(), index=False)
        ss.scores.append({"round": ss.round + 1, "hands": cur["n"], "observed_bb100": round(100 * xbar, 1),
                          "true_bb100": round(100 * mu, 1), "you": p / 100, "posterior": round(post, 3),
                          "brier_human": (p / 100 - label) ** 2, "brier_posterior": (post - label) ** 2})
        ss.stage = "reveal"
        st.rerun()
else:
    r = ss.scores[-1]
    verdict = "a long-run winner" if r["true_bb100"] > 0 else "a long-run loser"
    st.markdown(f"This player is {verdict}: true win rate **{r['true_bb100']:+.1f} bb/100** "
                f"(observed here: {r['observed_bb100']:+.1f} bb/100).")
    c1, c2 = st.columns(2)
    c1.metric("Your probability", f"{r['you']:.0%}", f"Brier {r['brier_human']:.3f}",
              delta_color="off", border=True, height="stretch")
    c2.metric("Bayesian posterior", f"{r['posterior']:.0%}", f"Brier {r['brier_posterior']:.3f}",
              delta_color="off", border=True, height="stretch")
    if st.button("Next round", icon=":material/arrow_forward:"):
        ss.round += 1
        ss.stage, ss.current = "guess", None
        st.rerun()
