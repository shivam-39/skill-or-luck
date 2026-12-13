import pathlib

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = pathlib.Path(__file__).resolve().parents[2] / "app"


def test_dashboard_runs():
    at = AppTest.from_file(str(APP / "app_pages/dashboard.py")).run(timeout=30)
    assert not at.exception


def test_game_plays_10_rounds_and_writes_csv(tmp_path, monkeypatch):
    out = tmp_path / "responses.csv"
    monkeypatch.setenv("SOL_RESPONSES", str(out))
    at = AppTest.from_file(str(APP / "app_pages/skill_or_luck.py")).run(timeout=30)
    at.checkbox(key="consent").check().run(timeout=30)
    for r in range(10):
        at.slider(key=f"guess_{r}").set_value(70).run(timeout=30)
        at.button[0].click().run(timeout=30)   # Submit
        assert not at.exception
        at.button[0].click().run(timeout=30)   # Next round
    df = pd.read_csv(out)
    assert len(df) == 10 and df.participant_id.nunique() == 1
    assert list(df.columns) == ["participant_id", "round", "timestamp", "matchup_id", "n_hands", "xbar_bb100",
                                "true_mu_bb100", "true_label", "human_prob", "posterior_prob"]
    assert df.human_prob.eq(0.7).all() and df.posterior_prob.between(0, 1).all()
    assert (df.true_mu_bb100.abs() >= 1).all() and "mirror_vs_ref" not in set(df.matchup_id)
    assert any("Final score" in s.value for s in at.subheader)
