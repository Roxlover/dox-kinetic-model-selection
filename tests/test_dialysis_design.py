import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simulation.design import compare_designs, expected_recovery
from src.simulation.dialysis import free_drug, through_membrane
from src.simulation.model_recovery import T_ACTUAL


def test_no_membrane_is_identity():
    q = lambda t: 40 * (1 - np.exp(-0.03 * np.asarray(t)))
    assert np.allclose(through_membrane(q, T_ACTUAL, 0), q(T_ACTUAL))


@pytest.mark.parametrize("t_half", [1.0, 4.0, 12.0])
def test_first_order_carrier_matches_analytic_two_step_solution(t_half):
    k1, km, q0 = 0.05, np.log(2) / t_half, 60.0
    q = lambda t: q0 * (1 - np.exp(-k1 * np.asarray(t)))
    exact = q0 * (1 - (km * np.exp(-k1 * T_ACTUAL) - k1 * np.exp(-km * T_ACTUAL)) / (km - k1))
    assert np.allclose(through_membrane(q, T_ACTUAL, t_half), exact, atol=1e-4)


def test_membrane_only_delays_release():
    q = lambda t: 30 * np.sqrt(np.asarray(t) / 144)
    obs = through_membrane(q, T_ACTUAL, 6.0)
    assert np.all(obs <= q(T_ACTUAL) + 1e-9)
    assert np.all(np.diff(obs) >= -1e-9)


def test_free_drug_control_is_first_order():
    assert free_drug(np.array([4.0]), 50.0, 4.0)[0] == pytest.approx(25.0)


def test_design_check_reports_every_model_and_overall():
    r = expected_recovery(T_ACTUAL, nsr=0.05, R=3)
    assert "ALL" in r.index and len(r) == 10
    assert ((r.recovery >= 0) & (r.recovery <= 1)).all()


def test_design_check_is_time_unit_invariant():
    a = compare_designs({"h": T_ACTUAL}, nsr=0.05, R=3)
    b = compare_designs({"min": T_ACTUAL * 60}, nsr=0.05, R=3)
    assert np.allclose(a.values, b.values)
