# P2 work log

## 2026-12-11
- Done: scaffold (common.md command), uv venv (Python 3.11), shared helpers (rng, results, plotting), manifest, seeds, experiments.yaml, collate/check_manifest, report skeleton and P2 section drafts, synthetic generator, estimators/bootstrap/bayes/power/sequential/ruin/human modules, E1, E2, E4, E5, E6, E7, H1 (H1 on simulated participants), problems 1, 2, 5, 6 and 8-13, 13 tests passing.
- All results so far are `source: synthetic` (development only; collate.py refuses them). Needs rerun with `--source ground_truth` after P1's S1/S2 data.
- For P1 (S2), synthetic population prior: m0 = 0 bb/hand, tau = 0.0345 bb/hand (3.45 bb/100), sigma = 14.9 bb/hand. Recompute from E5 once the real zoo is in.
- Broken/open: `latexmk` not installed (report not built); refs.bib entries are unverified; H1 awaits real data/human/responses.csv.
- Next: S1 hand-off of bayes.py; rerun everything on ground truth; verify references; build PDF; cross-review P1's sections.

## 2026-12-12 (sync with P1's merged code)
- Done: matchup roles in configs (mirror_vs_ref, o25_a70_b05_c07_vs_ref); E7 uses P1's e3_c_cv, E3 sigmas and drops P1's 100k pilot hands; E7 sigma now from the player's pool, not the null pool; data access via P1's sol.common.io; tests use P1's validate_hands and check bayes == P1's app stub; report wording updated for E3's small effect; transfer paragraph in 07; docs moved to docs/. 63 tests pass.
- Smoke-tested every P2 script with `--source ground_truth --quick` on fake chunks in a /tmp copy (correct matchups, c and pilot split picked up). Real results still synthetic.
- Ask P1: (1) commit fig_ground_truth.pdf and fig_e3_variance_reduction.pdf (only PNGs are in results/p1; collate needs the PDFs); (2) swap app/pages/2_Skill_or_Luck.py to `from sol.inference.bayes import posterior_prob_positive` (same results); (3) share the ground-truth chunks (data/ground_truth/<matchup>/chunk_*.parquet).
- Next: copy chunks in, `make p2-all`, check numbers, then collate.

## 2026-12-12 - first run on real ground truth (v1, commit 52b7544)
Run: `experiments/p2/<exp>.py --source ground_truth`, full sizes from configs/experiments.yaml, about 3 min in total. Matchups: mirror = `mirror_vs_ref`, win = `o25_a70_b05_c07_vs_ref` (8.2 bb/100, 2M hands; same as P1's E3). Per-run finding lines are in `results/p2/RESULTS_LOG.md`. **H1 not run**: `data/human/responses.csv` does not exist yet (the h1_human result in results/ is still the old synthetic one and will be refused by collate).

### Numbers (all bb/100 or bb per hand as stated; MC-SE in the tables)
| Exp | Result |
|---|---|
| E1 | sigma = 9.32 bb/hand (mirror pool). 5 bb/100: formula 214,768 hands, simulation 212,532 (-1%). 2 bb/100: 1,342,300 vs 1,427,403 (+6%). 10 bb/100: 53,692 vs 51,668 (-4%). |
| E2 | Per-hand profit skew 1.01, excess kurtosis 84.4. CLT and t: 0.951 (n=1k), 0.9525 (3k), 0.9545 (10k), 0.941 (30k), 0.9535 (100k); MC-SE 0.5 pp. Percentile bootstrap: 0.915 (1k), 0.945, 0.9575, 0.96, 0.945 (100k); MC-SE 1.0-1.4 pp. Block bootstrap: 0.9175, 0.9425, 0.945, 0.95, 0.9475. |
| E4 | Type I error when peeking: K=1 0.052, K=2 0.077, K=5 0.126, K=10 0.165, K=20 0.211, K=50 0.263, K=100 0.309 (MC-SE 0.5-1.0 pp). SPRT on raw profit: Type I 0.053, power 0.83, mean 137,958 hands under H1 (88,725 under H0), 0.68x the fixed-n requirement (201,719), cap never hit. SPRT on all-in-adjusted profit: Type I 0.034, power 0.87, 157,189 hands (0.71x). |
| E5 | True winners are 13.9% of players. PPV by n: 1k 0.30, 3k 0.44, 10k 0.63, 30k 0.73, 100k 0.79, 300k 0.85. Sensitivity: 0.12, 0.19, 0.40, 0.62, 0.82, 0.94. Population tau 9.99 bb/100, empirical-Bayes tau 9.83-9.96 across n (at calib n=10k: 9.96); m0 true -1.11, EB -1.14. |
| E6 | Player 8.2 bb/100, sigma 9.02. Ruin at B=100/250/500/1000/2000/4000: simulated 0.786/0.557/0.349/0.130/0.018/0.000 vs formula 0.817/0.603/0.364/0.132/0.017/0.0003. Formula bankroll for 5% ruin: 1,480 bb; simulated ruin there 0.042 (MC-SE 0.004). No paths hit the horizon. |
| E7 | Hands to decide at 5 bb/100: fixed raw 200,913; fixed all-in 194,293; fixed both 192,830 (-4.0%); SPRT raw 142,920; SPRT both 147,656; Bayesian sequential + EB 74,300 but Type I 0.35 (power 0.97), so not valid. Headline: best valid = SPRT raw, **1.41x** saving. Used P1's c = 4.67 and E3 sigmas (raw 9.013, both 8.830); P1's first 100k hands dropped. |

### Observations
1. **The stacked saving is much smaller on real data than on synthetic (1.4x vs 5.9x).** All of it comes from the sequential test; variance reduction adds nothing detectable on top (SPRT both 147,656 vs SPRT raw 142,920, within noise). The fixed-n saving from both reducers, 4.0%, matches P1's E3 (4.0%), a useful cross-check. Cause: all-ins are 0.46% of hands and corr(profit, pre-flop equity) is 0.085.
2. **Peeking inflates Type I error to about 0.31 at 100 looks** (from 0.05), nearly the same as on synthetic data (0.32), so this result does not depend on the data source. The SPRT keeps Type I at 0.053 and power at 0.83 with about 0.68x the hands, and never hit its cap.
3. **The sample-size formula works on these heavy tails** (kurtosis 84): within 1% of simulation at 5 bb/100, and 4-6% at 2 and 10 bb/100. Those two gaps are about the size of the grid-interpolation and Monte Carlo error (power SE 1.3 pp at R=1000); not investigated further.
4. **Coverage is nearly nominal despite kurtosis 84.** CLT and t are within about 1.5 MC-SE of 95% at every n; they are identical because n >= 1000. The only clear miss is the percentile bootstrap at n=1,000: 0.915 (2.5 MC-SE below 95%). Its misses are lopsided: 5.5% above vs 3.0% below, consistent with skew 1.01. The block bootstrap behaves like the plain one (0.9175), as expected for independent hands. With R=400 the bootstrap rows are noisy (+/- 1.1-1.4 pp), so nothing else in them is significant.
5. **E5 base rate and labels depend on two near-zero bots.** The two bots with |mu| < 2 bb/100 carry 70% of the weight. The mirror is labelled by its pool mean (-0.54, SE 0.66) although its true mu is 0 by symmetry. `o25_a70_b20_c00_vs_ref` (-0.09 bb/100 on 500k hands) has SE 1.33 bb/100, so its sign is unknown, yet it is labelled a loser and holds 35% of the players. If it is really positive, the true-winner base rate would be about 0.49, not 0.14, and every PPV and calibration number would change. PPV values should be read as relative to this labelling.
6. **A normal prior is badly calibrated for this population, with true or EB prior alike.** EB recovers tau (9.96 vs 9.99) and m0, so the moment estimator works, but the reliability curve is far below the diagonal: posterior 0.55 corresponds to 11% true winners, 0.85 to 29%, 0.96 to 71% (n=10k). The true prior and the EB prior give almost identical curves. The population is 70% near zero with long tails, which a single normal cannot describe. Report honestly; consider a two-component prior if time allows.
7. **E6: the Brownian formula matches the simulation** at B >= 500 and is conservative by about 3 pp at small B (0.786 vs 0.817 at B=100; discrete steps cannot cross 0 between hands). At the formula's 5% bankroll the simulated ruin is 0.042 (1.8 MC-SE below 0.05). No horizon truncation. This is the 8.2 bb/100 showcase player (not shifted to 5).
8. **Three different "raw fixed-n at 5 bb/100" numbers appear**: 214,768 (E1, sigma 9.32 from the mirror pool), 200,913 (E7, P1's sigma 9.013 for the showcase player) and 201,719 (E4, pilot sigma). They differ only through sigma. E1 should probably use the win-pool sigma, or the report must say E1 is for the mirror bot's sigma. Also note E4's pilot sigma (100k hands, kurtosis 84) has an error of about 0.13-0.3 bb/hand: the all-in-adjusted pilot sigma came out 9.48 vs raw 9.03, although the adjusted population sigma is smaller (9.21 vs 9.32 in ground_truth.csv). So E4's raw vs all-in-adjusted SPRT comparison is not reliable.
9. **E7's Bayesian sequential row used tau = 9.96 bb/100 from E5**, a very wide prior, so it stops early (74k hands) and has Type I 0.35 under mu = 0. This is a property of that prior and the stopping rule (peeking), not a bug; keep it listed as invalid.
10. The prior for P1's game from E5 is m0 = -1.11 bb/100, tau = 9.99 bb/100 (sigma 9.19). P1's own game prior (mean -3.0, sd 18.7) is for a different pool (15 bots, |mu| >= 1); decisions.md already states H1 scores the game's prior, so no action needed.

### Open items
- H1: needs real `data/human/responses.csv`.
- P1: commit `fig_ground_truth.pdf` and `fig_e3_variance_reduction.pdf` (only PNGs exist), otherwise `make collate` cannot pass.
- Decide on (5), (6) and (8) before writing the final E1/E5 text. Report text currently says E7 saving via `\res{e7_speedup_x}` and lists the wording about small variance reduction, which this run confirms.
- Matplotlib/fontconfig "not writable" warnings in the sandbox are harmless.

## 2026-12-13 - improvements: one sigma, SPRT operating characteristic, controlled E5 population, spike-and-slab prior, calibrated Bayesian stopping
Code: `bayes.py` gained `spike_slab_fit`, `spike_slab_prob_positive`, `discrete_prob_positive` (oracle) and `expected_calibration_error`, all computed in log space (a new test caught 0/0 underflow in the oracle). `sequential.py`: `run_sprt` has no pilot, so sigma = player pool sd; new `sprt_operating_characteristic` and `calibrate_bayes_threshold`. E1, E4 and E7 all use the win pool shifted to 0 / mu (decisions.md 2026-12-13). E5 was rewritten for the controlled population. 66 tests pass. Reran E1, E4, E5 and E7 on ground truth; E2, E6 and H1 are unchanged. `check_manifest`: every P2 experiment is OK; the only blockers are P1's two PDFs and the H1 data.

### Numbers
| Exp | Result |
|---|---|
| E1 | sigma = 9.02 bb/hand (win pool). 5 bb/100: formula 201,204, simulation 204,682 (+1.7%). |
| E4 | Peeking: K=1 0.052, K=10 0.165, K=100 0.309. SPRT raw: Type I 0.040, power 0.82, 135,502 hands = 0.67x fixed n (201,204), cap never hit. SPRT all-in adjusted: Type I 0.051, power 0.81, 129,214 hands. OC (SPRT designed for 5): true mu 0 -> rejects 0.042, 95k hands; 2 -> 0.28 (fixed n 0.26), 145k; 3.5 -> 0.59 (0.54), 161k; 5 -> 0.83 (0.80), 143k; 7.5 -> 0.97 (0.98), 89k; 10 -> 0.99 (1.00), 63k. |
| E5 | Population: mu in {-10,-5,-2,-1,0,1,2,5,10} bb/100, 40% exactly 0, true tau 3.06; 20k players on the 17 zoo styles. Base rate 0.30. PPV: 1k 0.37, 3k 0.43, 10k 0.53, 30k 0.65, 100k 0.79, 300k 0.85. Sensitivity: 0.07, 0.08, 0.11, 0.17, 0.28, 0.42. Normal EB tau 3.02-3.24 (3.04 at 10k). ECE at 10k: normal EB 0.201, spike-and-slab EB 0.068, true prior 0.002. Spike-and-slab pi0: 0.95 (1k), 0.00 (3k), 0.54 (10k), 0.62 (30k), 0.65 (100k), 0.64 (300k); true 0.40. |
| E7 | Fixed raw 200,913; all-in 194,293; both 192,830; SPRT raw 141,116; SPRT both 131,224 (best valid, **1.53x**). Bayes P>0.95: 134,772 hands, Type I 0.18, power 0.998 (invalid). Calibrated threshold 0.99 (null-path Type I 0.05): on fresh paths Type I 0.042, power 1.00, 240,392 hands. |

### Observations
1. **The three "raw n" numbers now agree**: 201,204 (E1), 201,204 (E4) and 200,913 (E7, P1's E3 sigma after dropping the pilot). This closes observation 8 from the previous run. The E4 raw vs adjusted SPRT comparison is now fair (both use pool sd): adjusted saves about 5% of hands, in line with E3.
2. **The SPRT's advantage does not depend on guessing mu1.** Its power is at least the fixed-n test's at every true mu from 2 to 5 bb/100, and it stops much earlier when the edge is large (63k hands at 10 bb/100 vs 201k). At 2 bb/100 both tests mostly miss (0.28 vs 0.26); the SPRT just reaches its verdict at 145k hands instead of 201k. Under H0 it stops after about 95k hands on average.
3. **E5 headline: getting the prior's variance right is not enough; the shape matters.** EB recovers tau almost exactly (3.04 vs 3.06), but the normal prior's ECE is 0.20 at every n from 1k to 300k: it does not shrink with data. Reason: 40% of players are exactly break-even, their xbar centres on 0, and a normal prior gives them P(mu>0) of about 0.5 forever. In the reliability table, posterior 0.55 means only 33% true winners and 0.84 means 62%, so the normal prior is overconfident. The spike-and-slab prior cuts ECE to 0.07 at 10k (Brier 0.204 vs 0.242; true prior 0.199). It is slightly underconfident at the low end (0.16 predicted, 0.23 actual).
4. **Spike-and-slab is weakly identified at small n.** The MLE pi0 jumps 0.95 -> 0.00 -> 0.54 for n = 1k, 3k, 10k. I checked that these are true likelihood maxima, not optimizer failures. At large n pi0 settles near 0.64 (true 0.40): a normal slab cannot fit the clumps at +/-1 and +/-2 bb/100, so the spike absorbs some of them. Report this as a limitation (done in 07).
5. **PPV is low and sensitivity lower.** At 10k hands only 53% of flagged winners are real, and only 11% of real winners get flagged. Even at 300k hands sensitivity is 0.42, because most winners are +1 or +2 bb/100. This replaces the previous run's base-rate concerns (observation 5), since the labels are now known by construction.
6. **Bayesian stopping: the naive rule is invalid and the calibrated rule is slow.** At P>0.95 Type I is 0.18 (lower than the previous 0.35, because the prior tau is now 3.04 instead of 9.96). Calibrating needs h = 0.99, which keeps Type I at 0.042 but takes 240k hands with power 1.00. Under H0 the rule almost never stops: mean null hands 944k vs the 1M cap. That is the same break-even problem as in E5: under a normal prior P(mu>0) stays near 0.5 for a mu = 0 player, so the rule never says "not a winner". The SPRT remains the best valid method.
7. The E7 headline changed from 1.41x to 1.53x. The best valid stack is now SPRT + both reducers (131k) rather than SPRT raw (141k), but the two differ by about 1.5 MC-SE, so variance reduction is still not a clear win on these bots.

### Open items
- H1 still needs `data/human/responses.csv`.
- P1 still needs to commit `fig_ground_truth.pdf` and `fig_e3_variance_reduction.pdf`.
- Report text updated: 04 methods (resampling, SPRT OC, Bayesian stopping, spike-and-slab), 05_results_p2 (E4, E5, E7), abstract, introduction contribution (iii)-(iv), conclusion, and 07 limitations (ii)-(iii). The PDF has not been built (`latexmk` is missing).

## 2026-12-13 - closing P1's open items for P2, PDF build, references
- Synced with Shivam's main (205a590). Remotes: `origin` = shivam-39/skill-or-luck, `fork` = aditipagey1/skill-or-luck; work goes straight to main.
- H1 is simulated by P1's decision: collate exempts `h1_human`; report (00, 01, 06, 07), H1 finding/caption and the `fake_responses` docstring say "simulated respondents". H1 rerun, numbers unchanged (12 respondents, Brier 0.256 vs 0.236, p=0.11).
- P1 cross-review: mu defined in bb per hand in 02_problem.tex; E4 caption gives both sigmas (mirror 9.32 for peeking, win pool 9.02 for SPRT/OC). E4 rerun, metrics unchanged.
- Figure captions in 05_results_p2.tex and the H1 figure are now the full caption.md text.
- PDF built with tectonic (`cd report && tectonic main.tex`): 14 pages, clean log, all 97 `\res` keys defined. `make report` still calls latexmk, which is not installed here.
- refs.bib: all 12 entries verified (AIVAT, DeepStack, Libratus, Wald, Johari et al., Malek et al., Efron 1979/2010, Kunsch, Brier, Tversky-Kahneman, Feller); P2 entries completed with volume, pages and DOI.
- Tests: 65 passed, 1 skipped (P1's stub test; stub deleted by P1). `scripts/check_manifest.py`: 11/11; collate OK.
- Remaining: title page still shows "P1 Name / P2 Name" in main.tex; optional test that the app calls `sol.inference.bayes.posterior_prob_positive`; whether to collect real H1 data instead of simulated respondents (team decision).

## 2026-12-13 - final report in IEEE format
- main.tex now uses IEEEtran conference format with the author block (Aditi Pagey, Shivam Yadav, UCSD emails), newtx Times fonts and IEEEtranN references; it builds with `tectonic main.tex`. Total 10 pages: main text through about page 6.5, references on page 7, Appendix A (full result tables) on pages 8-9, Appendix B (problem solutions) on page 10.
- H1 reframed as a simulated human-like judgement environment. The method is in the text: judges report logit^-1(k logit P_post + eps) with k = 1.6 and s = 1.0, the environment's tau is 3.45 bb/100 and sigma 14.9 bb per hand. Results now include the CI of the difference [-0.002, 0.044], extremity 0.226 vs 0.086, the largest gap at 1,000 hands, and the observation that 12 judges x 10 rounds is underpowered. Numbers are unchanged.
- Figures: captions describe each panel; E7 and H1 are now column-width; the E4 layout is fixed; figures 1-9 appear in order inside the main text.
- Appendix A tables come from `scripts/p2_tables.py` (8 tables). `make report` = collate + p2_tables + latexmk or tectonic.
- 65 tests passed, 1 skipped; collate exports 110 numbers.
