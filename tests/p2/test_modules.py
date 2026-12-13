import numpy as np
import pandas as pd
import pytest

from sol.common import rng as rngmod
from sol.inference import human
from sol.inference.bayes import (discrete_prob_positive, eb_prior, expected_calibration_error,
                                 spike_slab_fit, spike_slab_prob_positive)
from sol.inference.bootstrap import draw_seeds
from sol.inference.power import interp_crossing
from sol.inference.ruin import bankroll_for, ruin_formula, simulate_ruin
from sol.inference.sequential import (calibrate_bayes_threshold, peek_z_paths, run_sprt, sprt_bounds,
                                      sprt_operating_characteristic, type1_by_looks)


def test_seed_streams_reproducible_and_independent():
    a = rngmod.streams("e1_power", 2)
    b = rngmod.streams("e1_power", 2)
    assert a[0].random() == b[0].random()
    assert a[0].random() != a[1].random()


def test_ruin_formula_check_value():
    assert float(ruin_formula(0.05, 10.0, 1000)) == pytest.approx(np.exp(-1))
    assert float(ruin_formula(0.05, 10.0, bankroll_for(0.05, 0.05, 10.0))) == pytest.approx(0.05)


def test_ruin_simulation_matches_formula_gaussian_steps():
    rng = np.random.default_rng(0)
    pool = np.ascontiguousarray(rng.normal(0.3, 3.0, 400_000))
    B = 15.0
    st, _ = simulate_ruin(pool, B, 2000, 100_000, 400.0, draw_seeds(rng, 2000))
    f = float(ruin_formula(0.3, 3.0, B))
    # discrete steps can jump over 0, so the Brownian formula is slightly conservative
    assert (st == 1).mean() < f + 0.02
    assert f - (st == 1).mean() < 0.1


def test_peeking_inflates_type_one_error():
    rng = np.random.default_rng(1)
    pool = np.ascontiguousarray(rng.normal(0, 1, 100_000))
    Z = peek_z_paths(pool, 600, 10_000, 100, draw_seeds(rng, 600), 0.0)
    t1 = type1_by_looks(Z, [1, 100], 10_000, 100, 1.645)
    assert t1[100] > t1[1] + 0.08


def test_sprt_error_rates_near_nominal():
    rng = np.random.default_rng(2)
    pool = rng.normal(0, 5.0, 200_000)
    out = run_sprt(pool, pool, rng, m=100, mu1=0.2, alpha=0.05, beta=0.2, max_b=3000, R=600)
    assert out["typeI"] < 0.09
    assert out["power"] > 0.7
    A, B = sprt_bounds(0.05, 0.2)
    assert A > 0 > B


def test_interp_crossing():
    assert interp_crossing([1, 10, 100], [0.1, 0.5, 0.9], 0.7) == pytest.approx(31.62, rel=0.01)


def test_eb_prior_recovers_tau():
    rng = np.random.default_rng(3)
    mu = rng.normal(0.0, 0.03, 20_000)
    n, sigma = 100_000, 10.0
    xbar = mu + rng.normal(0, sigma / np.sqrt(n), mu.size)
    m0, tau = eb_prior(xbar, sigma, n)
    assert abs(m0) < 0.002 and tau == pytest.approx(0.03, rel=0.1)


def test_human_pipeline():
    df = human.simulate_judges(np.random.default_rng(4), 12, 10)
    df["true_label"] = df.true_label.astype(int)
    df["brier_human"] = (df.human_prob - df.true_label) ** 2
    df["brier_post"] = (df.posterior_prob - df.true_label) ** 2
    t = human.participant_table(df)
    assert len(t) == 12
    out = human.paired_test(t, 500, np.random.default_rng(5))
    assert 0 <= out["pvalue"] <= 1 and out["ci_lo"] <= out["mean_diff"] <= out["ci_hi"]
    assert isinstance(human.by_n(df), pd.DataFrame)


def test_spike_slab_recovers_parameters_and_is_calibrated():
    rng = np.random.default_rng(6)
    N, se = 20_000, 0.01
    spike = rng.random(N) < 0.5
    mu = np.where(spike, 0.0, rng.normal(0.01, 0.03, N))
    x = mu + rng.normal(0, se, N)
    fit = spike_slab_fit(x, se)
    assert fit["pi0"] == pytest.approx(0.5, abs=0.05)
    assert fit["tau1"] == pytest.approx(0.03, rel=0.15)
    p = spike_slab_prob_positive(x, se, **fit)
    assert expected_calibration_error(p, mu > 0) < 0.03


def test_discrete_prior_posterior_and_ece():
    mus, w = np.array([-0.05, 0.0, 0.05]), np.array([0.25, 0.5, 0.25])
    p = discrete_prob_positive(np.array([0.0, 1.0, -1.0]), 0.01, mus, w)
    assert p[1] == pytest.approx(1.0) and p[2] == pytest.approx(0.0, abs=1e-12)
    assert expected_calibration_error(np.array([0.05, 0.95]), np.array([0, 1])) == pytest.approx(0.05)


def test_sprt_oc_and_bayes_calibration():
    rng = np.random.default_rng(7)
    pool = rng.normal(0, 5.0, 100_000)
    rows = sprt_operating_characteristic(pool, [0.0, 0.2, 0.4], rng, m=100, mu1=0.2, alpha=0.05, beta=0.2,
                                         max_b=3000, R=300)
    rej = [r["sprt_reject"] for r in rows]
    assert rej[0] < 0.1 < rej[1] < rej[2]
    assert rows[2]["sprt_mean_hands"] < rows[1]["sprt_mean_hands"]
    h, tab = calibrate_bayes_threshold(pool, rng, m=100, max_b=500, sigma=5.0, m0=0.0, tau=0.3, alpha=0.05, R=200)
    assert h in [r["threshold"] for r in tab]
    assert [r for r in tab if r["threshold"] == h][0]["typeI"] <= 0.05
