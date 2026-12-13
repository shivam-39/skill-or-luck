"""Helpers shared by P2 experiment scripts (config, CLI, matchup choice)."""
import argparse
import pathlib

import numpy as np
import yaml

from sol.inference import estimators as est

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_cfg(exp_key):
    return yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())[exp_key]


def parse_args(desc, extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--source", choices=["synthetic", "ground_truth"], default="synthetic")
    ap.add_argument("--quick", action="store_true", help="tiny replicate counts for smoke tests")
    if extra:
        extra(ap)
    return ap.parse_args()


def matchup(source, role):
    """Matchup id for `role` ('mirror' or 'win') from configs/experiments.yaml `matchups`."""
    mid = load_cfg("matchups")[source][role]
    if source == "ground_truth" and mid not in set(est.ground_truth_table().matchup_id):
        raise KeyError(f"{mid!r} (role {role}) is not in data/ground_truth/ground_truth.csv")
    return mid


def pool_mean(x):
    return float(np.mean(x))


def quick(cfg, args, **overrides):
    """Return a copy of cfg with reduced sizes when --quick is given."""
    c = dict(cfg)
    if args.quick:
        c.update(overrides)
    return c
