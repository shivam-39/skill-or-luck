import numpy as np
import pytest
from scipy.stats import norm

from sol.common.schema import HAND_COLUMNS, validate_hands
from sol.inference import bayes, power, synthetic
from sol.inference.bootstrap import ci_block_boot, ci_boot_percentile
from sol.inference.estimators import ci_clt, ci_t


def _coverage(sampler, true_mu, R, n, method, rng):
    hit = 0
    for _ in range(R):
        lo, hi = method(sampler(n, rng))
        hit += lo <= true_mu <= hi
    return hit / R


def test_coverage_normal():
    rng = np.random.default_rng(1)
    samp = lambda n, r: r.normal(0.0, 1.0, n)
    for name, f in {
        "clt": lambda x: ci_clt(x, 0.05),
        "t": lambda x: ci_t(x, 0.05),
        "boot": lambda x: ci_boot_percentile(x, 0.05, 499, rng),
        "block": lambda x: ci_block_boot(x, 0.05, 499, None, rng),
    }.items():
        c = _coverage(samp, 0.0, 1000, 200, f, rng)
        assert 0.93 <= c <= 0.97, (name, c)


def test_t_undercovers_on_skewed():
    rng = np.random.default_rng(2)
    samp = lambda n, r: r.exponential(1.0, n)
    c_t = _coverage(samp, 1.0, 4000, 20, lambda x: ci_t(x, 0.05), rng)
    assert c_t < 0.94  # known skew-driven under-coverage


def test_posterior_hand_computation():
    # m0=0, tau=0.1, sigma=10, n=10000, xbar=0.05:
    # prec = 100 + 100 = 200 ; mean = (0 + 10000*0.05/100)/200 = 0.025 ; sd = sqrt(1/200)
    mean, sd = bayes.posterior(0.05, 10_000, 10.0, 0.0, 0.1)
    assert mean == pytest.approx(0.025)
    assert sd == pytest.approx(np.sqrt(1 / 200))
    assert bayes.posterior_prob_positive(0.05, 10_000, 10.0, 0.0, 0.1) == pytest.approx(
        norm.cdf(0.025 / np.sqrt(1 / 200)))
    # tuple form used by P1's game
    assert bayes.posterior_prob_positive(0.05, 10_000, 10.0, prior=(0.0, 0.1)) == pytest.approx(
        bayes.posterior_prob_positive(0.05, 10_000, 10.0, 0.0, 0.1))


def test_matches_p1_game_stub():
    import importlib.util
    import pathlib
    stub_path = pathlib.Path(__file__).resolve().parents[2] / "app" / "posterior.py"
    if not stub_path.exists():
        pytest.skip("P1's app stub not present")
    spec = importlib.util.spec_from_file_location("p1_posterior_stub", stub_path)
    stub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub)
    prior = (-0.03, 0.187)  # game prior from decisions.md (mean -3.0, sd 18.7 bb/100), bb/hand
    for xbar, n, sigma in [(0.05, 1_000, 9.0), (-0.1, 10_000, 11.0), (0.2, 50_000, 6.0)]:
        assert bayes.posterior_prob_positive(xbar, n, sigma, prior=prior) == pytest.approx(
            stub.posterior_prob_positive(xbar, n, sigma, prior), abs=1e-12)


def test_n_required_check_value():
    assert power.n_required(0.05, 10.0, 0.05, 0.8) == pytest.approx(247_000, rel=0.01)
    assert power.power_theory(0.05, 10.0, power.n_required(0.05, 10.0), 0.05) == pytest.approx(0.8, abs=1e-6)


def test_synthetic_schema_and_unbiasedness():
    rng = np.random.default_rng(3)
    df = synthetic.make_synthetic(200_000, 0.05, rng, "t")
    assert set(df.columns) == set(HAND_COLUMNS)
    for c, dt in HAND_COLUMNS.items():
        if dt != "string":
            assert str(df[c].dtype) == dt, c
    validate_hands(df)
    se = df.profit_bb.std() / np.sqrt(len(df))
    assert abs(df.profit_bb.mean() - 0.05) < 4 * se
    assert df.profit_allin_adj_bb.std() < df.profit_bb.std()  # adjustment reduces variance
