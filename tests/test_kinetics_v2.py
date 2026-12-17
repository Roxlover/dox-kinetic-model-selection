import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.kinetics_v2 import (_build_specs, _bl_inverse, aic_gaussian, aicc_gaussian,
                                      akaike_weights, fit_curve, MODEL_ORDER)

T = np.array([0, 2, 4, 6, 8, 24, 48, 72, 96, 120, 144], dtype=float)
SPECS = _build_specs()

TRUE = {  # well-identified parameter sets on the experimental time grid (hours)
    "Zero-order": [0.08],
    "First-order": [10.0, 0.03],
    "Higuchi": [0.9],
    "Hixson-Crowell": [12.0, 0.004],
    "Korsmeyer-Peppas": [1.2, 0.45],
    "Weibull": [12.0, 40.0, 0.8],
    "Baker-Lonsdale": [15.0, 0.0015],
    "Gompertz": [12.0, 2.0, 0.5],
    "Peppas-Sahlin": [1.5, 0.02],
}


@pytest.mark.parametrize("name", MODEL_ORDER)
def test_every_model_starts_at_zero(name):
    q = SPECS[name].func(np.array([1e-9]), TRUE[name])
    assert abs(q[0]) < 1e-3


@pytest.mark.parametrize("name", MODEL_ORDER)
def test_noise_free_parameter_recovery(name):
    q = SPECS[name].func(T, TRUE[name])
    table, fits = fit_curve(T, q, models=[name])
    f = fits[name]
    assert f.rss < 1e-6
    for got, want in zip(f.params.values(), TRUE[name]):
        assert got == pytest.approx(want, rel=0.05)


def test_zero_time_point_is_excluded_from_n():
    q = SPECS["Higuchi"].func(T, TRUE["Higuchi"])
    table, _ = fit_curve(T, q)
    assert (table["n"] == 10).all()


def test_aicc_matches_hand_calculation():
    rss, n, k = 2.5, 10, 3
    aic = n * np.log(rss / n) + 2 * k
    assert aic_gaussian(rss, n, k) == pytest.approx(aic)
    assert aicc_gaussian(rss, n, k) == pytest.approx(aic + 2 * k * (k + 1) / (n - k - 1))


def test_aicc_undefined_when_too_few_points():
    assert np.isnan(aicc_gaussian(1.0, 4, 3))


def test_akaike_weights_sum_to_one_and_order():
    w = akaike_weights([10.0, 12.0, 20.0])
    assert w.sum() == pytest.approx(1.0)
    assert w[0] > w[1] > w[2]


def test_baker_lonsdale_inversion_is_consistent():
    F = np.linspace(0.01, 0.99, 50)
    g = 1.5 * (1 - (1 - F) ** (2 / 3)) - F
    assert _bl_inverse(g) == pytest.approx(F, abs=1e-3)


def test_negative_measurements_are_not_clipped():
    q = SPECS["Higuchi"].func(T, TRUE["Higuchi"]).copy()
    q[1] = -2.6
    table, fits = fit_curve(T, q, models=["Higuchi"])
    resid = q[T > 0] - fits["Higuchi"].q_pred
    assert resid.min() < -2.0       # the negative point shows up as a residual


def test_model_recovery_higuchi_dominates_under_small_noise():
    rng = np.random.default_rng(0)
    clean = SPECS["Higuchi"].func(T, TRUE["Higuchi"])
    wins = 0
    for _ in range(20):
        y = clean + rng.normal(0, 0.15, size=T.size)
        y[0] = 0.0
        table, _ = fit_curve(T, y)
        wins += table.iloc[0]["model"] == "Higuchi"
    assert wins >= 12
