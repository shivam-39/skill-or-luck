# common.md — Skill or Luck? Statistical Limits of Judging a Poker Player

Shared technical reference for both team members. Read this first, then your own file (`p1.md` or `p2.md`).

- **P1 = Engine & Product owner.** Builds the poker simulator, the ground-truth data, the variance-reduction study, the demo/game, and the performance work.
- **P2 = Inference & Report owner.** Builds the statistics library, runs the inference experiments, analyses the human study, writes the problem-set solutions, and leads collation of the final report.

Both members get about 20 hours. Both members write report sections. Neither member edits the other's folders.

---

## 1. Project in one paragraph

We ask how many poker hands it takes to show that a player truly wins, and how much better statistics can cut that number. P1 builds a Monte Carlo heads-up no-limit hold'em engine with parametrized bots whose true win rates are fixed by simulating millions of hands. P2 uses those hands as ground truth to test classical, bootstrap, sequential and Bayesian methods. The experiments answer six research questions (RQ1–RQ6) plus one combined experiment (E7) that measures the total saving when all methods are stacked. An interactive "Skill or Luck?" game tests whether human intuition matches the Bayesian posterior.

### Research questions → experiments → owner

| RQ | Question (short) | Experiment | Owner | Main figure |
|---|---|---|---|---|
| RQ1 | Hands needed for 80% power at α = 0.05; formula vs simulation | E1 Sample size | P2 | Power vs n |
| RQ2 | CI coverage of CLT, t, bootstrap, block bootstrap on heavy tails | E2 CI coverage | P2 | Coverage vs n |
| RQ3 | Variance and n saved by all-in equity adjustment (+ card-luck control variate) | E3 Variance reduction | P1 | Bars of n needed |
| RQ4 | Type I inflation from peeking; does SPRT fix it | E4 Peeking + SPRT | P2 | Error rate vs looks |
| RQ5 | Share of apparent winners who truly win, by n | E5 Bayesian base rate | P2 | PPV vs n (+ calibration) |
| RQ6 | Bankroll for a target risk of ruin; Brownian formula vs simulation | E6 Risk of ruin | P2 | Ruin prob vs bankroll |
| — | Combined: how fast can we tell, with every trick stacked | E7 Combined | P2 (uses P1 data) | n needed per method stack |
| — | Human intuition vs posterior | H1 Human study | P1 collects, P2 analyses | Brier: human vs posterior |
| — | Engine speed and correctness | PERF / EQ | P1 | Speedup table |

---

## 2. Where the innovation is

The professor asked us to innovate. These are the points the report should claim, each tied to an owner.

1. **Ground truth from game mechanics, not an assumed distribution (P1).** Every estimator is scored against a known true μ. Most course projects assume normal data; ours is heavy-tailed because it comes from real betting.
2. **Two unbiased variance reducers (P1).** (a) All-in equity adjustment, a simplified AIVAT. (b) A new card-luck control variate: hero's pre-flop equity against the villain's actual cards has known mean 0.5 by symmetry, so subtracting c·(equity − 0.5) removes card luck without bias.
3. **Stacked savings, E7 (P2 with P1 data).** We report one headline number: the factor by which variance reduction × SPRT × an empirical-Bayes prior cuts the hands needed, compared with a fixed-n t-test on raw results.
4. **Empirical-Bayes prior (P2).** The prior is estimated from the observed population, not assumed. We check it against the true population.
5. **Human vs posterior (P1 + P2).** A game with a Brier-score comparison and a paired hypothesis test on real participants.
6. **Auto-generated numbers in LaTeX (both).** Every number in the report comes from a results file through a macro, so the text cannot drift from the experiments.

---

## 3. How p1.md and p2.md fit together

```
           P1: ENGINE & PRODUCT                          P2: INFERENCE & REPORT
  ┌─────────────────────────────────┐          ┌──────────────────────────────────────┐
  │ evaluator → equity → game → bots│          │ synthetic stand-in data (day 1)      │
  │            ↓                    │          │ estimators / bootstrap / SPRT / Bayes│
  │ simulate → hands.parquet ───────┼─ S1/S2 ─▶│ E1 E2 E4 E5 E6 E7  (rerun on real)   │
  │ ground_truth.csv ───────────────┼─────────▶│                                      │
  │ E3 variance reduction           │          │ bayes.posterior() API ───────┐       │
  │ Streamlit app + game ◀──────────┼──────────┼──────────────────────────────┘       │
  │   ↓ data/human/responses.csv ───┼─────────▶│ H1 human study analysis              │
  └─────────────────────────────────┘          └──────────────────────────────────────┘
                     │                                          │
                     └──────── results/p1, results/p2 ──────────┘
                                         ↓
                        scripts/collate.py  (P2 leads, both run)
                                         ↓
                  report/figures + report/generated/numbers.tex → main.pdf
```

**The key decoupling:** P2 never waits for P1. On day 1, P2 writes a synthetic generator that outputs the exact same file schema (section 6) as P1's simulator. Every P2 script takes `--source synthetic|ground_truth`. When P1 delivers real data, P2 reruns with one flag change.

**The two contracts** that must not change without both agreeing:
1. The hand-record schema (section 6).
2. The metric keys in `results/manifest.yaml` (section 9).

Any change to either goes in `notes/shared/decisions.md` with a date and both names.

### Sync points

| Sync | When | P1 delivers | P2 delivers |
|---|---|---|---|
| S0 | Start (hour 1 each) | Repo scaffold, `schema.py`, `io.py`, CI | `rng.py`, `results.py`, `plotting.py`, manifest, report skeleton, synthetic sample |
| S1 | P1 ≈ hour 10 | Mirror match (μ = 0) and 1 showcase matchup in `data/ground_truth/`, 200k-hand sample committed | `sol.inference.bayes` posterior API (P1's game needs it) |
| S2 | P1 ≈ hour 14 | Full bot zoo ground truth, all-in and control-variate columns filled | E1, E2 draft results on synthetic data |
| S3 | P1 ≈ hour 17 | Game live; human data collection starts | All experiments rerun on real data |
| S4 | Both ≈ hour 18 | Freeze: tag `results-freeze` | Collation run, report draft assembled |
| S5 | Final | Cross-review of P2's sections | Cross-review of P1's sections; final PDF |

Start human data collection as early as S3 allows. Participants need days to respond.

---

## 4. Technical conventions

### Units (most common source of mistakes)

| Quantity | Stored as | Reported in text as |
|---|---|---|
| Per-hand profit X_i | big blinds (bb) per hand, `float64` | — |
| Win rate μ | bb per hand | **bb/100** (multiply by 100) |
| Standard deviation σ | bb per hand | bb per hand (say so in every caption) |
| Bankroll B | bb | bb |
| Equity | probability in [0, 1] | percentage points (pp) |

Write the unit in every column name: `profit_bb`, `mu_bb100`, `sigma_bb`.

### Game rules (fixed; P1 implements, P2 relies on them)

- Heads-up no-limit hold'em, blinds 0.5 / 1 bb, both stacks reset to 100 bb every hand (so hands are independent).
- The button alternates each hand. The button posts the small blind and acts first pre-flop and last post-flop.
- Action set: fold, check/call, bet ½ pot, bet 1 pot, all-in. At most 3 bets or raises per street.
- "Hero" is the bot under test (seat recorded); profit is always from hero's side. The game is zero-sum, so villain profit = −hero profit.

### Randomness and reproducibility

- One master seed per experiment, stored in `configs/seeds.yaml`.
- Child streams via `numpy.random.SeedSequence(master).spawn(k)`. Never call `np.random.seed`. Never use the global `random` module in simulation code.
- Each simulation chunk records its seed, so any chunk can be regenerated.
- Every experiment script runs with one command and writes everything it produces under `results/<owner>/<exp_id>/`.

### Environment

```
python 3.11
numpy, numba, scipy, statsmodels, pandas, pyarrow,
matplotlib, plotly, streamlit, pyyaml, tqdm, pytest,
treys            # validation only, to cross-check our evaluator
```

Pin versions in `requirements.txt` after the first install (`pip freeze | grep -E "numpy|numba|scipy|..." > requirements.txt`).

### Git workflow

- `main` is protected: changes go through pull requests, and the other person reviews.
- Branch names: `p1/<topic>` and `p2/<topic>`.
- Folder ownership is enforced by habit: you only edit files in your own folders (section 5). Shared folders (`src/sol/common`, `configs/seeds.yaml`, `results/manifest.yaml`, `report/main.tex`) need the other person's approval on the PR.
- Large data is **not** committed. `data/ground_truth/` and `data/synthetic/` are in `.gitignore` and shared through a shared drive folder. Small samples in `data/sample/` are committed.
- CI (GitHub Actions) runs `pytest tests/` on every PR.

---

## 5. Folder structure

Owner tags: **[P1]**, **[P2]**, **[shared]** (edit only with the other's review), **[gen]** (generated by scripts, never edited by hand).

```
skill-or-luck/
├── README.md                         [shared]  how to install, run, reproduce
├── Makefile                          [shared]  one-command targets (section 10)
├── requirements.txt                  [shared]
├── pyproject.toml                    [shared]  makes `sol` importable (pip install -e .)
├── .gitignore                        [shared]
├── .github/workflows/tests.yml       [P1]      CI
├── docs/plan/                        [shared]  common.md, p1.md, p2.md (this plan)
├── configs/
│   ├── seeds.yaml                    [shared]  master seed per experiment
│   ├── bots.yaml                     [P1]      bot zoo parameters
│   └── experiments.yaml              [P2]      n grids, replicate counts, priors
├── src/sol/
│   ├── __init__.py
│   ├── common/                       [shared]
│   │   ├── schema.py                 (P1 writes, P2 reviews) hand-record columns + validator
│   │   ├── io.py                     (P1 writes) read/write parquet chunks
│   │   ├── rng.py                    (P2 writes) SeedSequence helpers
│   │   ├── results.py                (P2 writes) save_result() used by every experiment
│   │   └── plotting.py               (P2 writes) one figure style for the whole report
│   ├── engine/                       [P1]
│   │   ├── cards.py  evaluator.py  equity.py  game.py
│   │   ├── bots.py   simulate.py   adjust.py
│   └── inference/                    [P2]
│       ├── synthetic.py  estimators.py  bootstrap.py  power.py
│       ├── sequential.py bayes.py       ruin.py       human.py
├── experiments/
│   ├── p1/                           [P1]  gen_ground_truth.py, validate_equity.py,
│   │                                       bench_perf.py, e3_variance_reduction.py
│   └── p2/                           [P2]  e1_power.py, e2_coverage.py, e4_peeking_sprt.py,
│                                           e5_bayes_ppv.py, e6_ruin.py, e7_combined.py,
│                                           h1_human_study.py
├── app/                              [P1]  streamlit_app.py, pages/
├── data/
│   ├── sample/                       [P1]  small committed samples (≤ 20 MB)
│   ├── synthetic/                    [P2]  gitignored
│   ├── ground_truth/                 [P1]  gitignored; shared drive; ground_truth.csv IS committed
│   └── human/                        [P1 writes via app, P2 reads]  responses.csv
├── results/
│   ├── manifest.yaml                 [shared]  expected experiments, metric keys, figures
│   ├── p1/                           [P1]  one subfolder per experiment + RESULTS_LOG.md
│   ├── p2/                           [P2]  one subfolder per experiment + RESULTS_LOG.md
│   └── final/                        [gen]  summary.csv from collate.py
├── problems/
│   ├── theory/                       [P1: p03,p04,p07]  [P2: p01,p02,p05,p06]  .tex
│   └── python/                       [P2]  p08–p13 .py
├── notes/
│   ├── p1/                           [P1]  LOG.md (work log), hours.md
│   ├── p2/                           [P2]  LOG.md, hours.md
│   └── shared/                       [shared]  decisions.md, meetings.md
├── report/
│   ├── main.tex                      [shared]  (P2 owns layout)
│   ├── refs.bib                      [shared]  (P2 verifies every entry)
│   ├── sections/                     per-file owner, see section 11
│   ├── figures/                      [gen]  copied by collate.py
│   └── generated/numbers.tex         [gen]  written by collate.py
├── scripts/
│   ├── collate.py                    [P2]
│   └── check_manifest.py             [P2]
└── tests/
    ├── common/                       [shared]
    ├── p1/                           [P1]
    └── p2/                           [P2]
```

### Command to create the structure (run once, by P1, then push)

macOS / Linux / Git Bash on Windows:

```bash
mkdir -p skill-or-luck && cd skill-or-luck && \
mkdir -p .github/workflows docs/plan configs \
  src/sol/{common,engine,inference} \
  experiments/{p1,p2} app/pages \
  data/{sample,synthetic,ground_truth,human} \
  results/{p1,p2,final} \
  problems/{theory,python} \
  notes/{p1,p2,shared} \
  report/{sections,figures,generated} \
  scripts tests/{common,p1,p2} && \
touch README.md Makefile requirements.txt pyproject.toml .gitignore \
  .github/workflows/tests.yml \
  configs/{seeds.yaml,bots.yaml,experiments.yaml} \
  src/sol/__init__.py \
  src/sol/common/{__init__,schema,io,rng,results,plotting}.py \
  src/sol/engine/{__init__,cards,evaluator,equity,game,bots,simulate,adjust}.py \
  src/sol/inference/{__init__,synthetic,estimators,bootstrap,power,sequential,bayes,ruin,human}.py \
  experiments/p1/{gen_ground_truth,validate_equity,bench_perf,e3_variance_reduction}.py \
  experiments/p2/{e1_power,e2_coverage,e4_peeking_sprt,e5_bayes_ppv,e6_ruin,e7_combined,h1_human_study}.py \
  app/streamlit_app.py \
  results/manifest.yaml results/p1/RESULTS_LOG.md results/p2/RESULTS_LOG.md \
  notes/p1/{LOG,hours}.md notes/p2/{LOG,hours}.md notes/shared/{decisions,meetings}.md \
  report/{main.tex,refs.bib} \
  report/sections/{00_abstract,01_introduction,02_problem,03_engine,04_methods,04c_variance_reduction,05_results_p1,05_results_p2,06_demo_human,07_discussion,08_conclusion,A_problems}.tex \
  scripts/{collate,check_manifest}.py \
  tests/{common,p1,p2}/__init__.py \
  data/{sample,synthetic,ground_truth,human}/.gitkeep \
  report/{figures,generated}/.gitkeep results/final/.gitkeep && \
printf 'data/synthetic/*\n!data/synthetic/.gitkeep\ndata/ground_truth/*\n!data/ground_truth/.gitkeep\n!data/ground_truth/ground_truth.csv\n__pycache__/\n*.pyc\n.ipynb_checkpoints/\nreport/*.aux\nreport/*.log\nreport/*.out\nreport/*.bbl\nreport/*.blg\nreport/*.fls\nreport/*.fdb_latexmk\n.venv/\n' > .gitignore && \
git init -b main && echo "structure created"
```

Then copy `common.md`, `p1.md`, `p2.md` into `docs/plan/`, commit, push, and have P2 clone. P2 must **not** run the command again; P2 clones.

Windows PowerShell without Git Bash: install Git for Windows and use Git Bash, which runs the command above unchanged.

`pyproject.toml` minimum (so `import sol` works everywhere):

```toml
[project]
name = "sol"
version = "0.1.0"
requires-python = ">=3.11"
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"
[tool.setuptools.packages.find]
where = ["src"]
```

Then each person runs: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .`

---

## 6. Contract 1 — the hand-record schema

One row per hand. Files: `data/ground_truth/<matchup_id>/chunk_<k>.parquet` (P1) and `data/synthetic/<name>/chunk_<k>.parquet` (P2). Both sources use these columns exactly.

| Column | dtype | Meaning |
|---|---|---|
| `hand_id` | int64 | 0-based within matchup |
| `matchup_id` | string | e.g. `tagA_vs_ref` |
| `chunk_seed` | int64 | entropy of the chunk's SeedSequence |
| `hero_button` | bool | hero on the button this hand |
| `profit_bb` | float64 | hero realized profit, bb |
| `allin` | bool | an all-in was called before the river finished |
| `allin_street` | int8 | 0 pre-flop, 1 flop, 2 turn, 3 river; −1 if no all-in |
| `pot_at_allin_bb` | float64 | final pot (both contributions) when all-in was called; NaN if none |
| `hero_invested_bb` | float64 | hero total contribution to the pot; always filled |
| `hero_equity_allin` | float64 | hero equity vs villain's actual cards at the all-in moment; NaN if none |
| `profit_allin_adj_bb` | float64 | `equity × pot − invested` if all-in, else `profit_bb` |
| `hero_preflop_equity` | float64 | hero equity vs villain's actual hole cards before the flop (for the control variate) |
| `showdown` | bool | hand reached showdown |

`ground_truth.csv` (committed, one row per matchup):

`matchup_id, hero_bot, villain_bot, n_hands, master_seed, mu_bb100, sigma_bb, se_mu_bb100, mu_adj_bb100, sigma_adj_bb, skew, excess_kurtosis, allin_frac`

`schema.py` sketch (P1 writes it at S0; both import it):

```python
HAND_COLUMNS = {
    "hand_id": "int64", "matchup_id": "string", "chunk_seed": "int64",
    "hero_button": "bool", "profit_bb": "float64", "allin": "bool",
    "allin_street": "int8", "pot_at_allin_bb": "float64",
    "hero_invested_bb": "float64", "hero_equity_allin": "float64",
    "profit_allin_adj_bb": "float64", "hero_preflop_equity": "float64",
    "showdown": "bool",
}

def validate_hands(df):
    missing = set(HAND_COLUMNS) - set(df.columns)
    assert not missing, f"missing columns: {missing}"
    assert (df.loc[~df.allin, "profit_allin_adj_bb"] == df.loc[~df.allin, "profit_bb"]).all()
    assert df.hero_preflop_equity.between(0, 1).all()
    assert df.loc[df.allin, "hero_equity_allin"].between(0, 1).all()
```

---

## 7. Key formulas (shared reference)

Sample size for a one-sided test of μ > 0:

```latex
n \approx \left( \frac{(z_{\alpha} + z_{\beta})\,\sigma}{\mu} \right)^2
```

Check: σ = 10, μ = 0.05 bb/hand, α = 0.05, power 0.8 → n ≈ 247,000.

All-in equity adjustment (unbiased because realized payoff has conditional expectation equal to the equity payoff once no decisions remain):

```latex
\tilde{X}_i = \begin{cases} e_i \, P_i - I_i & \text{if hand } i \text{ is all-in} \\ X_i & \text{otherwise} \end{cases}
```

Card-luck control variate (E_i = hero pre-flop equity vs villain's cards; E[E_i] = 0.5 by symmetry; c estimated on a separate pilot sample so it stays unbiased):

```latex
Y_i = \tilde{X}_i - c\,(E_i - 0.5), \qquad c^{*} = \frac{\operatorname{Cov}(\tilde{X}, E)}{\operatorname{Var}(E)}
```

Normal–Normal posterior:

```latex
\mu \mid \bar{x} \sim N\!\left( \frac{m_0/\tau^2 + n\bar{x}/\sigma^2}{1/\tau^2 + n/\sigma^2},\; \frac{1}{1/\tau^2 + n/\sigma^2} \right)
```

Risk of ruin (Brownian approximation, infinite horizon): P(ruin) ≈ exp(−2μB/σ²). Check: μ = 0.05, σ = 10, B = 1000 → e^(−1) ≈ 0.37.

Monte Carlo equity precision: n = z²·p(1−p)/e². For p = 0.5, e = 0.01: n ≈ 9,604.

---

## 8. How each person maintains results

Both people follow the same rules. Details specific to each role are in `p1.md` and `p2.md`.

### One folder per experiment

```
results/<owner>/<exp_id>/
├── metrics.json      # flat dict of the manifest keys for this experiment (numbers only)
├── config.json       # every parameter + master seed + git commit + timestamp + data source
├── table_*.csv       # any tables behind the figure
├── fig_<exp_id>.pdf  # vector, for LaTeX
├── fig_<exp_id>.png  # 200 dpi, for quick viewing
├── caption.md        # draft figure caption, 1–3 sentences, units stated
└── README.md         # 3 lines: question, one-sentence finding with the number, caveats
```

Never write files there by hand. Use `save_result()` from `sol.common.results` (P2 writes it at S0):

```python
import json, subprocess, datetime, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]

def save_result(owner, exp_id, metrics, config, figures=None, tables=None,
                caption="", finding="", source="synthetic"):
    out = ROOT / "results" / owner / exp_id
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=ROOT).stdout.strip() or "nogit"
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    config = {**config, "git_commit": commit, "timestamp": stamp, "data_source": source}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    for name, fig in (figures or {}).items():
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    for name, df in (tables or {}).items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "caption.md").write_text(caption)
    (out / "README.md").write_text(f"# {exp_id}\n\nFinding: {finding}\n\nSource: {source}, commit {commit}\n")
    with open(ROOT / "results" / owner / "RESULTS_LOG.md", "a") as f:
        f.write(f"| {stamp} | {exp_id} | {source} | {commit} | {finding} |\n")
```

### Logs

- `results/<owner>/RESULTS_LOG.md`: appended automatically on every run. Never delete lines; a later run supersedes an earlier one.
- `notes/<owner>/LOG.md`: written by hand at the end of each work session: what was done, what broke, what was decided, what is next. Five lines is enough.
- `notes/<owner>/hours.md`: a table `date | hours | task id`. This is the evidence for the ~20 hours each.
- `notes/shared/decisions.md`: any change to a contract, rule, or scope cut. Date, what, why, both initials.

### Rules for honest results

- A number appears in the report only if it is in a `metrics.json` produced by a committed script.
- Negative or unexpected results are kept and reported (for example, if block bootstrap equals plain bootstrap, that is expected because our hands are independent; say so).
- Every Monte Carlo estimate in the report states its own Monte Carlo error (for a coverage or rejection rate p from R replicates: √(p(1−p)/R)).
- Synthetic-data results are labelled `source: synthetic` and never go in the final report. `collate.py` refuses them.

---

## 9. Contract 2 — `results/manifest.yaml` (metric keys)

This file lists every number the report will use. Agree on it at S0; add keys later only through `decisions.md`.

```yaml
experiments:
  eq_validation: {owner: p1, figure: null,
    keys: [eq_mc_max_abs_err_pp, eq_mc_samples, eval_5card_category_check_passed]}
  perf:          {owner: p1, figure: null,
    keys: [perf_evals_per_sec_python, perf_evals_per_sec_numba, perf_speedup_x, perf_hands_per_sec]}
  ground_truth:  {owner: p1, figure: fig_ground_truth,
    keys: [gt_n_matchups, gt_hands_total, gt_sigma_bb_showcase, gt_kurtosis_showcase, gt_mirror_mu_bb100]}
  e3_variance_reduction: {owner: p1, figure: fig_e3_variance_reduction,
    keys: [e3_allin_frac, e3_sigma_raw_bb, e3_sigma_allin_bb, e3_sigma_cv_bb, e3_sigma_both_bb,
           e3_var_red_allin_pct, e3_var_red_both_pct, e3_n_raw, e3_n_both, e3_unbiased_pvalue]}
  e1_power:      {owner: p2, figure: fig_e1_power,
    keys: [e1_n_formula_mu5, e1_n_empirical_mu5, e1_sigma_bb]}
  e2_coverage:   {owner: p2, figure: fig_e2_coverage,
    keys: [e2_cov_clt_1k, e2_cov_t_1k, e2_cov_boot_1k, e2_cov_block_1k,
           e2_cov_clt_100k, e2_cov_boot_100k, e2_mc_se]}
  e4_peeking_sprt: {owner: p2, figure: fig_e4_peeking,
    keys: [e4_typeI_k1, e4_typeI_k10, e4_typeI_k100, e4_sprt_typeI, e4_sprt_power,
           e4_sprt_mean_n_ratio]}
  e5_bayes_ppv:  {owner: p2, figure: fig_e5_ppv,
    keys: [e5_ppv_n10k, e5_ppv_n100k, e5_tau_true_bb100, e5_tau_eb_bb100]}
  e6_ruin:       {owner: p2, figure: fig_e6_ruin,
    keys: [e6_ruin_sim_B1000, e6_ruin_formula_B1000, e6_bankroll_5pct_bb]}
  e7_combined:   {owner: p2, figure: fig_e7_combined,
    keys: [e7_n_raw_fixed, e7_n_best, e7_speedup_x]}
  h1_human:      {owner: p2, figure: fig_h1_human,
    keys: [h1_n_participants, h1_n_rounds, h1_brier_human, h1_brier_posterior, h1_pvalue]}
```

Keys are lowercase, start with a letter, and contain only letters, digits and underscores. Values are plain numbers (bools become 0/1).

---

## 10. Collating both halves

P2 leads collation; either person can run it. Collation is mechanical, so it can be repeated as often as needed.

### Makefile targets

```make
p1-all:      ## P1: regenerate all P1 results from seeds
	python experiments/p1/validate_equity.py && python experiments/p1/bench_perf.py && \
	python experiments/p1/gen_ground_truth.py && python experiments/p1/e3_variance_reduction.py
p2-all:      ## P2: rerun all P2 experiments on ground truth
	for e in e1_power e2_coverage e4_peeking_sprt e5_bayes_ppv e6_ruin e7_combined h1_human_study; do \
	  python experiments/p2/$$e.py --source ground_truth || exit 1; done
test:
	pytest -q tests
collate:
	python scripts/check_manifest.py && python scripts/collate.py
report: collate
	cd report && latexmk -pdf main.tex
all: test p1-all p2-all report
```

(Makefile lines start with a tab.)

### `scripts/collate.py` (reference implementation)

```python
"""Merge results/p1 + results/p2 into report inputs. Fails loudly on gaps."""
import json, shutil, sys, pathlib, yaml, csv

ROOT = pathlib.Path(__file__).resolve().parents[1]
manifest = yaml.safe_load((ROOT / "results/manifest.yaml").read_text())["experiments"]
rows, macros, errors = [], [], []

for exp_id, spec in manifest.items():
    d = ROOT / "results" / spec["owner"] / exp_id
    if not (d / "metrics.json").exists():
        errors.append(f"{exp_id}: no metrics.json"); continue
    cfg = json.loads((d / "config.json").read_text())
    if cfg.get("data_source") == "synthetic" and exp_id not in ("eq_validation", "perf"):
        errors.append(f"{exp_id}: still on synthetic data")
    m = json.loads((d / "metrics.json").read_text())
    for k in spec["keys"]:
        if k not in m:
            errors.append(f"{exp_id}: missing key {k}"); continue
        v = m[k]
        txt = f"{v:,.0f}" if isinstance(v, (int, float)) and abs(v) >= 1000 else f"{v:.3g}"
        macros.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{txt}}}")
        rows.append({"exp": exp_id, "owner": spec["owner"], "key": k, "value": v,
                     "commit": cfg.get("git_commit")})
    if spec.get("figure"):
        src = d / f"{spec['figure']}.pdf"
        if src.exists(): shutil.copy(src, ROOT / "report/figures" / src.name)
        else: errors.append(f"{exp_id}: missing {src.name}")

(ROOT / "report/generated/numbers.tex").write_text("% AUTO-GENERATED by collate.py\n" + "\n".join(macros) + "\n")
with open(ROOT / "results/final/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["exp", "owner", "key", "value", "commit"]); w.writeheader(); w.writerows(rows)

if errors:
    print("COLLATION PROBLEMS:\n  " + "\n  ".join(errors)); sys.exit(1)
print(f"OK: {len(rows)} numbers, figures copied.")
```

In LaTeX, use numbers only through the `\res{key}` macro (defined in `main.tex`, section 11). An unknown key prints a bold `??key` in the PDF, so a missing number is visible instead of silently wrong.

### Collation procedure (at S4 and again before submission)

1. Both people merge their last PRs. CI is green.
2. Both run their `make p1-all` / `make p2-all` from a clean checkout. Compare the new `metrics.json` with the previous run; any change larger than Monte Carlo error must be explained in `decisions.md`.
3. Tag the commit `results-freeze`.
4. P2 runs `make collate`. It must print `OK`. Fix every listed problem at its source, never in the generated files.
5. Each person pastes their `caption.md` text into their own section's `\caption{}`.
6. `make report`. Check page count (10–12 including references).
7. Cross-review: P1 reads P2's sections, P2 reads P1's sections, each looking for unit errors (bb vs bb/100), unsupported claims, and figures that do not answer their research question.
8. Final build, submit, tag `submitted`.

---

## 11. The report (10–12 pages including references)

### Page budget and ownership

Assumes `article` class, 11 pt, 1-inch margins, single column. If the course requires another template, keep the proportions.

| File | Section | Pages | Writer | Reviewer |
|---|---|---|---|---|
| `00_abstract.tex` | Abstract | 0.25 | P2 | P1 |
| `01_introduction.tex` | Importance, related work | 0.75 | P2 | P1 |
| `02_problem.tex` | Problem statement, RQ1–RQ6 | 0.5 | P2 | P1 |
| `03_engine.tex` | Simulator, bots, ground truth, validation, performance | 1.5 | P1 | P2 |
| `04_methods.tex` | 4.1 sample size, 4.2 CIs, 4.4 SPRT, 4.5 Bayes/EB, 4.6 ruin | 1.75 | P2 | P1 |
| `04c_variance_reduction.tex` | 4.3 all-in adjustment + control variate, unbiasedness proof sketch | 0.5 | P1 | P2 |
| `05_results_p1.tex` | Ground-truth facts, E3 | 0.75 | P1 | P2 |
| `05_results_p2.tex` | E1, E2, E4, E5, E6, E7 | 2.5 | P2 | P1 |
| `06_demo_human.tex` | App and game (P1), H1 analysis (P2) | 0.75 | both | both |
| `07_discussion.tex` | Limitations, what transfers to A/B tests and fund evaluation | 0.5 | both | both |
| `08_conclusion.tex` | Conclusion | 0.25 | P2 | P1 |
| `A_problems.tex` | Problem set, 13 problems with compact solutions | 1.5 | split (section 12) | other |
| refs | References | 0.5 | P2 | P1 |
| | **Total** | **≈ 11.5** | | |

Figures: at most 8 in the main text (E1, E2, E3, E4, E5, E6, E7, H1). Ground-truth or performance material goes in tables.

Check with the professor whether the problem-set appendix counts toward the page limit. If it does and you run long, move problems 8–13 solutions to the repository and cite it.

### `main.tex` skeleton

```latex
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref,xcolor}
\usepackage[numbers]{natbib}
\input{generated/numbers.tex}
\makeatletter
\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\textbf{\textcolor{red}{??\detokenize{#1}}}\fi}
\makeatother
\newcommand{\bbh}{\,bb/100}
\title{Skill or Luck? Statistical Limits of Judging a Poker Player}
\author{P1 Name \and P2 Name}
\date{\today}
\begin{document}
\maketitle
\input{sections/00_abstract}
\input{sections/01_introduction}
\input{sections/02_problem}
\input{sections/03_engine}
\input{sections/04_methods}
\input{sections/04c_variance_reduction}
\input{sections/05_results_p1}
\input{sections/05_results_p2}
\input{sections/06_demo_human}
\input{sections/07_discussion}
\input{sections/08_conclusion}
\bibliographystyle{plainnat}
\bibliography{refs}
\appendix
\input{sections/A_problems}
\end{document}
```

Usage in text: `Adjusting all-in hands cut variance by \res{e3_var_red_allin_pct}\%.`

Figure template (everyone uses it):

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.9\linewidth]{figures/fig_e1_power.pdf}
  \caption{<from caption.md>. $\sigma$ in bb per hand; win rates in bb/100.}
  \label{fig:e1}
\end{figure}
```

Overleaf option: link Overleaf to the GitHub repo and edit `report/` there. Still only edit your own section files.

### References (start list; P2 verifies every entry against the publisher page before submission)

| Key | Reference | Used in |
|---|---|---|
| `burch2018aivat` | Burch, Schmid, Moravčík, Morrill, Bowling. AIVAT: A new variance reduction technique for agent evaluation in imperfect information games. AAAI 2018 | 4.3, E3 |
| `moravcik2017deepstack` | Moravčík et al. DeepStack: Expert-level AI in heads-up no-limit poker. Science 2017 | intro (used AIVAT) |
| `brown2018libratus` | Brown, Sandholm. Superhuman AI for heads-up no-limit poker: Libratus beats top professionals. Science 2018 | intro |
| `wald1945sprt` | Wald. Sequential tests of statistical hypotheses. Ann. Math. Stat. 1945 | 4.4, E4 |
| `johari2017peeking` | Johari, Koomen, Pekelis, Walsh. Peeking at A/B tests: why it matters, and what to do about it. KDD 2017 | E4, discussion |
| `malek2017sequential` | Malek, Katariya, Chow, Ghavamzadeh. Sequential multiple hypothesis testing with type I error control. AISTATS 2017 (course list) | E4 |
| `efron1979bootstrap` | Efron. Bootstrap methods: another look at the jackknife. Ann. Stat. 1979 | 4.2, E2 |
| `kunsch1989block` | Künsch. The jackknife and the bootstrap for general stationary observations. Ann. Stat. 1989 | 4.2, E2 |
| `efron2010largescale` | Efron. Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction. Cambridge 2010 | 4.5, E5 |
| `brier1950` | Brier. Verification of forecasts expressed in terms of probability. Monthly Weather Review 1950 | H1 |
| `tversky1971smallnumbers` | Tversky, Kahneman. Belief in the law of small numbers. Psychological Bulletin 1971 | H1, intro |
| `feller1968` | Feller. An Introduction to Probability Theory and Its Applications, Vol. 1, 3rd ed. Wiley 1968 | 4.6 ruin |

These come from memory and are unverified. Check authors, year, venue and title for each, and add DOIs.

---

## 12. Problem set split (13 problems)

| # | Problem | Type | Owner | Where solution lives |
|---|---|---|---|---|
| 1 | Derive the sample-size formula | Theory | P2 | `problems/theory/p01.tex` |
| 2 | Compute n for given μ, σ, α, power | Theory | P2 | `p02.tex` |
| 3 | All-in adjustment keeps the expected value | Theory | P1 | `p03.tex` |
| 4 | Adjusted estimator has variance ≤ original (law of total variance) | Theory | P1 | `p04.tex` |
| 5 | Normal–Normal posterior by hand | Theory | P2 | `p05.tex` |
| 6 | Ruin probability for a random walk with drift | Theory | P2 | `p06.tex` |
| 7 | Monte Carlo samples for ±1 pp equity error | Theory | P1 | `p07.tex` |
| 8–13 | CLT coverage, power curve, peeking, bootstrap vs block, ruin sim, true winners | Python | P2 | `problems/python/p08.py`…`p13.py` (small, fast versions of E1–E6 using `sol.inference`) |

`A_problems.tex` inputs each `.tex` file in order. Each solution ≤ 8 lines.

---

## 13. Scope cuts (agreed in advance)

If time runs short, cut in this order and log it in `decisions.md`:

1. "Guess the equity" game mode (P1).
2. E6 risk of ruin experiment (keep the formula and problem 6) (P2).
3. Control variate part of E3 (keep the all-in adjustment) (P1).
4. BCa bootstrap and the mSPRT extension (P2).
5. Hosted deployment of the app (run it locally and include screenshots) (P1).

Never cut: ground truth, E1, E2, E3 all-in part, E4, E5, the human study (even with few participants, report it honestly), the report's reference checks.

---

## 14. Final checklist (both sign off)

- [ ] `make all` runs from a clean clone on both machines
- [ ] CI green on `main`
- [ ] `collate.py` prints OK, no synthetic sources
- [ ] No `??` markers in the PDF
- [ ] Every figure caption states units and n or R
- [ ] Every Monte Carlo rate quotes its Monte Carlo error
- [ ] Page count 10–12 including references
- [ ] Every reference verified
- [ ] `notes/p1/hours.md` and `notes/p2/hours.md` each total about 20 h
- [ ] README explains install, reproduce, and app link
- [ ] Deadline confirmed against the course calendar
