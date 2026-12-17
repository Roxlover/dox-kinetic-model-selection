import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simulation.fastfit import rank_models
from src.simulation.model_recovery import T_ACTUAL, TMAX
from src.simulation.robustness import (CRITERIA, PLATEAU_MODELS, build_plateau_scenarios,
                                       criterion_values, make_noise, score_all)


@pytest.mark.parametrize("model", PLATEAU_MODELS)
@pytest.mark.parametrize("f", [0.1, 0.5, 0.95])
def test_plateau_scenarios_reach_requested_fraction(model, f):
    sc = [s for s in build_plateau_scenarios(fractions=(f,), per_model=2)
          if s["true_model"] == model]
    for s in sc:
        q = s["func"](np.array([TMAX]), [])[0]
        assert q / 90.0 == pytest.approx(f, abs=2e-3)


def test_ar1_noise_has_requested_marginal_sd_and_correlation():
    rng = np.random.default_rng(0)
    e = np.stack([make_noise("ar1", np.ones(50), 2.0, rng, rho=0.7) for _ in range(4000)])
    assert e.std() == pytest.approx(2.0, rel=0.03)
    r = np.corrcoef(e[:, :-1].ravel(), e[:, 1:].ravel())[0, 1]
    assert r == pytest.approx(0.7, abs=0.03)


def test_proportional_noise_scales_with_signal():
    rng = np.random.default_rng(1)
    clean = np.linspace(1, 10, 10)
    e = np.stack([make_noise("proportional", clean, 1.0, rng) for _ in range(4000)])
    sd = e.std(axis=0)
    assert sd[-1] == pytest.approx(1.0, rel=0.05)
    assert sd[0] == pytest.approx(0.1, rel=0.1)


def test_aicc_matches_reference_ranking():
    rng = np.random.default_rng(2)
    y = 12 * (1 - np.exp(-0.03 * T_ACTUAL)) + rng.normal(0, 0.3, T_ACTUAL.size)
    names, rss, p = score_all(T_ACTUAL, y)
    v = criterion_values(rss, p, T_ACTUAL.size, y)
    n2, a2, _ = rank_models(T_ACTUAL, y)
    assert names == n2
    assert np.allclose(v["AICc"], a2)
    assert set(v) == set(CRITERIA)


def test_r2_never_prefers_a_nested_simpler_model():
    """Plain R2 cannot penalise parameters: Weibull (3 params) nests First-order (2)."""
    rng = np.random.default_rng(3)
    y = 12 * (1 - np.exp(-0.03 * T_ACTUAL)) + rng.normal(0, 0.3, T_ACTUAL.size)
    names, rss, p = score_all(T_ACTUAL, y)
    r2 = -criterion_values(rss, p, T_ACTUAL.size, y)["R2"]
    assert r2[names.index("Weibull")] >= r2[names.index("First-order")] - 1e-9
