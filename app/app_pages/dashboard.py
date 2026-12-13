"""Dashboard: bankroll paths, confidence funnel, sample size and risk of ruin for a chosen mu and sigma."""
import numpy as np
import pandas as pd
import streamlit as st

from sol.engine.adjust import n_required

st.caption(
    "How many poker hands does it take to tell a winning player from a lucky one? "
    "Set a true win rate, a standard deviation, a number of hands, and a bankroll. "
    "The Skill or luck? page asks you to judge a real simulated player."
)

with st.container(border=True):
    c1, c2 = st.columns(2)
    mu100 = c1.slider("True win rate μ (bb/100)", -20.0, 30.0, 8.0, 0.5)
    sigma = c2.slider("Standard deviation σ (bb per hand)", 2.0, 20.0, 9.0, 0.5)
    n = c1.slider("Number of hands", 1_000, 500_000, 100_000, 1_000)
    bankroll = c2.slider("Bankroll B (bb)", 10, 5_000, 1_000, 10)
mu = mu100 / 100

m1, m2 = st.columns(2)
if mu > 0:
    m1.metric(
        "Hands for 80% power",
        f"{n_required(mu, sigma):,.0f}",
        delta_description="one-sided test, alpha 0.05",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Risk of ruin",
        f"{np.exp(-2 * mu * bankroll / sigma**2):.1%}",
        delta_description="Brownian formula, exp(−2μB/σ²)",
        border=True,
        height="stretch",
    )
else:
    m1.metric(
        "Hands for 80% power",
        "∞",
        delta_description="win rate is not positive",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Risk of ruin",
        "100%",
        delta_description="win rate is not positive",
        border=True,
        height="stretch",
    )

# 20 bankroll paths with normal increments, sampled at 500 checkpoints (exact for normal steps).
rng = np.random.default_rng(0)
steps = np.linspace(0, n, 501).astype(int)
dt = np.diff(steps)
paths = bankroll + np.concatenate(
    [np.zeros((20, 1)), np.cumsum(rng.normal(mu * dt, sigma * np.sqrt(dt), (20, len(dt))), axis=1)],
    axis=1,
)
bank = pd.DataFrame({"hands": steps, "expected": bankroll + mu * steps})
for i, path in enumerate(paths):
    bank[f"path {i + 1}"] = path
st.echarts_chart(
    {
        "legend": {"data": ["expected"]},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": bank},
        "xAxis": {"type": "value", "name": "hands"},
        "yAxis": {"type": "value", "name": "bankroll (bb)"},
        "series": [
            *[
                {
                    "type": "line",
                    "showSymbol": False,
                    "encode": {"x": "hands", "y": f"path {i + 1}"},
                    "lineStyle": {"width": 1, "opacity": 0.45},
                    "tooltip": {"show": False},
                }
                for i in range(20)
            ],
            {
                "type": "line",
                "name": "expected",
                "showSymbol": False,
                "encode": {"x": "hands", "y": "expected"},
                "markLine": {
                    "symbol": "none",
                    "data": [{"yAxis": 0, "label": {"formatter": "ruin"}}],
                },
            },
        ],
    },
    height=380,
    alt="Simulated bankrolls can hit ruin even when the expected path keeps rising.",
)

# 95% range of the observed win rate around the true win rate.
ns = np.logspace(2, np.log10(max(n, 1_000)), 200)
half = 1.96 * sigma / np.sqrt(ns) * 100
band = pd.DataFrame({
    "hands": ns,
    "lower edge (bb/100)": mu100 - half,
    "band width (bb/100)": 2 * half,
    "upper edge (bb/100)": mu100 + half,
    "true win rate (bb/100)": np.full_like(ns, mu100),
})
hidden = {
    "type": "line",
    "name": "95% range",
    "stack": "band",
    "stackStrategy": "all",
    "showSymbol": False,
    "tooltip": {"show": False},
    "lineStyle": {"width": 0},
}
st.echarts_chart(
    {
        "legend": {"data": ["95% range", "true win rate"]},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": band},
        "xAxis": {"type": "log", "name": "hands"},
        "yAxis": {"type": "value", "name": "win rate (bb/100)"},
        "series": [
            {**hidden, "encode": {"x": "hands", "y": "lower edge (bb/100)"}},
            {
                **hidden,
                "encode": {"x": "hands", "y": "band width (bb/100)"},
                "areaStyle": {"opacity": 0.2},
            },
            {
                "type": "line",
                "name": "true win rate",
                "showSymbol": False,
                "encode": {
                    "x": "hands",
                    "y": "true win rate (bb/100)",
                    "tooltip": ["upper edge (bb/100)", "true win rate (bb/100)", "lower edge (bb/100)"],
                },
                "markLine": {
                    "symbol": "none",
                    "data": [{"yAxis": 0, "label": {"formatter": "break-even"}}],
                },
            },
        ],
    },
    height=380,
    alt="The range of observed win rates shrinks toward the true win rate as the number of hands grows.",
)
st.caption("Normal increments are used for speed; real poker results have heavier tails.")
