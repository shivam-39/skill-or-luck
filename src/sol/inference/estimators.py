"""Data access and classical confidence intervals.

Resampling scheme (E1, E2, E4, E6): a matchup's full pool (>= 2M hands) is treated as the
population; samples of size n are drawn WITH replacement. The pool mean is the target mu.
"""
import pathlib

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm, t as t_dist

from sol.common.io import read_hands

ROOT = pathlib.Path(__file__).resolve().parents[3]
_DIRS = {"synthetic": ROOT / "data" / "synthetic", "ground_truth": ROOT / "data" / "ground_truth"}


def load_columns(source, matchup_id, columns):
    """DataFrame with `columns` of the matchup pool, read through P1's sol.common.io (same layout
    for both sources: <root>/<matchup_id>/chunk_<k>.parquet)."""
    d = _DIRS[source] / matchup_id
    if not any(d.glob("chunk_*.parquet")):
        hint = ("run `python -m sol.inference.synthetic`" if source == "synthetic"
                else "copy P1's chunks from the shared drive into data/ground_truth/")
        raise FileNotFoundError(f"no chunks in {d}; {hint}")
    return read_hands(matchup_id, root=_DIRS[source], columns=list(columns))


def load_profits(source, matchup_id, column="profit_bb"):
    """1-D float64 array of `column` for the whole matchup pool."""
    return load_columns(source, matchup_id, [column])[column].to_numpy(dtype=np.float64)


def ground_truth_table():
    return pd.read_csv(ROOT / "data" / "ground_truth" / "ground_truth.csv")


def true_mu(source, matchup_id):
    """True win rate in bb/hand. Ground truth: ground_truth.csv. Synthetic: configured drift."""
    if source == "ground_truth":
        gt = ground_truth_table().set_index("matchup_id")
        return float(gt.loc[matchup_id, "mu_bb100"]) / 100.0
    cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())["synthetic"]
    return float(cfg["matchups"][matchup_id])


def ci_clt(x, alpha=0.05):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    z = norm.ppf(1 - alpha / 2)
    return m - z * se, m + z * se


def ci_t(x, alpha=0.05):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = t_dist.ppf(1 - alpha / 2, len(x) - 1)
    return m - q * se, m + q * se


def mc_se(p, R):
    """Monte Carlo standard error of a rate p from R replicates."""
    return float(np.sqrt(p * (1 - p) / R))


def skew_kurt(x):
    x = np.asarray(x, float)
    z = (x - x.mean()) / x.std()
    return float((z**3).mean()), float((z**4).mean() - 3.0)
