# Skill or Luck? Statistical Limits of Judging a Poker Player

How many poker hands does it take to show that a player truly wins, and how much can better statistics cut that number?

We build a Monte Carlo heads-up no-limit hold'em simulator with parametrized bots whose true win rates are known, then use those hands as ground truth to test classical, bootstrap, sequential and Bayesian methods. A small "Skill or Luck?" game compares human intuition with the Bayesian posterior.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q tests
make p1-all                      # regenerate P1 results (~5 min)
make p2-synthetic                # P2 experiments on synthetic stand-in data (development)
make p2-all                      # P2 experiments on P1's ground truth
make check                       # manifest status
make report                      # collate results and build the PDF
streamlit run app/streamlit_app.py   # dashboard + Skill or Luck? game
```

## Layout

- `src/sol/engine/` — cards, hand evaluator, equity, game, bots, simulator (P1)
- `src/sol/inference/` — estimators, bootstrap, SPRT, Bayes, ruin (P2)
- `experiments/` — one script per experiment; outputs go to `results/`
- `app/` — Streamlit demo and game
- `report/` — LaTeX report; numbers come from `results/` via `scripts/collate.py`
- `docs/` — project plan (`docs/common.md` has layout, ownership and contracts)

Large simulation data (`data/ground_truth/`) is not in git; it is shared separately.
