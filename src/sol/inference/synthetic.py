"""Synthetic stand-in for P1's hands, using the exact hand-record schema (common.md section 6).

Per hand: 70% small pot Normal(0,1.5); 25% medium pot Laplace(0,5); 5% all-in with stake
S~U(20,100), equity e~Beta(2,2), hero wins w.p. e. Hero preflop equity E~Beta(2,2) enters the
profit as k(E-0.5), k=5. Drift mu (bb/hand) is added to every hand. All noise has mean 0, so the
true win rate is exactly mu.

Run `python -m sol.inference.synthetic` to write the two 2M-hand development pools.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import yaml

from sol.common.io import write_chunk
from sol.common.rng import streams

ROOT = pathlib.Path(__file__).resolve().parents[3]
K_COUPLING = 5.0


def make_synthetic(n, mu, rng, matchup_id="syn", chunk_seed=0, start_id=0, k=K_COUPLING):
    u = rng.random(n)
    small = u < 0.70
    medium = (u >= 0.70) & (u < 0.95)
    allin = u >= 0.95

    E = rng.beta(2, 2, n)                      # hero preflop equity vs villain's cards
    noise = np.where(small, rng.normal(0, 1.5, n), rng.laplace(0, 5, n))
    S = rng.uniform(20, 100, n)
    e = rng.beta(2, 2, n)
    win = rng.random(n) < e
    allin_profit = np.where(win, S, -S)

    drift = mu + k * (E - 0.5)
    profit = np.where(allin, allin_profit, noise) + drift
    adj = np.where(allin, (2 * e - 1) * S + drift, profit)

    return pd.DataFrame({
        "hand_id": np.arange(start_id, start_id + n, dtype=np.int64),
        "matchup_id": pd.Series([matchup_id] * n, dtype="string"),
        "chunk_seed": np.full(n, chunk_seed, dtype=np.int64),
        "hero_button": (np.arange(start_id, start_id + n) % 2 == 0),
        "profit_bb": profit.astype(np.float64),
        "allin": allin,
        "allin_street": np.where(allin, 0, -1).astype(np.int8),
        "pot_at_allin_bb": np.where(allin, 2 * S, np.nan),
        "hero_invested_bb": np.where(allin, S, np.abs(np.where(medium, noise, 0.0))),
        "hero_equity_allin": np.where(allin, e, np.nan),
        "profit_allin_adj_bb": adj.astype(np.float64),
        "hero_preflop_equity": E,
        "showdown": allin | (u < 0.85),
    })


def make_population(n_pool, mus_bb100, rng):
    """Pools of per-hand profits (bb) for population members: one zero-mean base pool shifted
    by each mu (keeps the heavy-tailed shape). Returns {mu_bb100: float64 array}."""
    base = make_synthetic(n_pool, 0.0, rng)["profit_bb"].to_numpy()
    return {float(m): base + m / 100.0 for m in mus_bb100}


def write_pool(name, mu, n, exp_cfg_chunk=500_000):
    rng_list = streams("synthetic", 2 * 1000)
    out = ROOT / "data" / "synthetic" / name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("chunk_*.parquet"):
        old.unlink()
    idx = 0 if mu != 0 else 1
    k = 0
    for start in range(0, n, exp_cfg_chunk):
        m = min(exp_cfg_chunk, n - start)
        rng = rng_list[idx * 1000 + k]
        df = make_synthetic(m, mu, rng, matchup_id=name, chunk_seed=idx * 1000 + k, start_id=start)
        write_chunk(df, name, k, root=out.parent)   # P1's writer: same layout + schema validation
        k += 1
    return out


def main():
    cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())["synthetic"]
    for name, mu in cfg["matchups"].items():
        p = write_pool(name, mu, cfg["pool_n"])
        print(f"wrote {name} (mu={mu} bb/hand, n={cfg['pool_n']}) -> {p}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
