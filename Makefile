PY ?= python

p1-all:      ## P1: regenerate all P1 results from seeds
	$(PY) -m sol.engine.equity && $(PY) experiments/p1/validate_equity.py && $(PY) experiments/p1/bench_perf.py && \
	$(PY) experiments/p1/gen_ground_truth.py && $(PY) experiments/p1/e3_variance_reduction.py

p2-all:      ## P2: rerun all P2 experiments on ground truth (H1: simulated judgement environment)
	for e in e1_power e2_coverage e4_peeking_sprt e5_bayes_ppv e6_ruin e7_combined; do \
	  $(PY) experiments/p2/$$e.py --source ground_truth || exit 1; done
	$(PY) experiments/p2/h1_human_study.py --source synthetic

p1-final:    ## P1 on existing ground truth (no re-simulation)
	$(PY) experiments/p1/validate_equity.py && $(PY) experiments/p1/bench_perf.py && \
	$(PY) experiments/p1/gen_ground_truth.py --from-existing && $(PY) experiments/p1/e3_variance_reduction.py

p2-synthetic: ## P2: development run on synthetic data
	$(PY) -m sol.inference.synthetic
	for e in e1_power e2_coverage e4_peeking_sprt e5_bayes_ppv e6_ruin e7_combined; do \
	  $(PY) experiments/p2/$$e.py --source synthetic || exit 1; done

test:
	pytest -q tests

check:
	$(PY) scripts/check_manifest.py

collate:
	$(PY) scripts/check_manifest.py && $(PY) scripts/collate.py

report: collate
	$(PY) scripts/p2_tables.py
	cd report && (command -v latexmk >/dev/null && latexmk -pdf main.tex || tectonic main.tex)

all: test p1-all p2-all report

.PHONY: p1-all p1-final p2-all p2-synthetic test check collate report all
