"""SeedSequence helpers. Never use np.random.seed or the global `random` module."""
import pathlib

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]


def seed_for(exp_id: str) -> int:
    raw = yaml.safe_load((ROOT / "configs" / "seeds.yaml").read_text())
    # seeds.yaml is grouped by owner (p1:/p2:); also accept a flat file
    seeds = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            seeds.update(v)
        else:
            seeds[k] = v
    if exp_id not in seeds:
        raise KeyError(f"no master seed for {exp_id!r} in configs/seeds.yaml")
    return int(seeds[exp_id])


def streams(exp_id: str, k: int) -> list[np.random.Generator]:
    """k independent generators spawned from the experiment's master seed."""
    ss = np.random.SeedSequence(seed_for(exp_id))
    return [np.random.default_rng(c) for c in ss.spawn(k)]


def stream(exp_id: str) -> np.random.Generator:
    return streams(exp_id, 1)[0]
