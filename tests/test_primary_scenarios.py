"""Regression tests for the primary data set and the Dox-derived model-recovery scenarios.

Guards against the shared-time-vector bug: in the primary data the pH groups have different sampling
times (pH 3.6 without 96 h, pH 5.5 without 144 h). Building the pH 5.5 scenarios on the pH 3.6 time
vector mis-pairs observations silently and changed the reported recovery (63.4 -> 59.2% at NSR 3%).
Expected values come from the validated manuscript run (revised_primary_model_recovery_raw.csv,
sha256 8a6dddf8...): R = 80, seed 2026, cell id = position in product(scenarios, designs, NSR)."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.kinetics_v2 import fit_curve, load_release_long
from src.simulation.model_recovery import (DESIGNS, NSR_LEVELS, build_scenarios, curves_by_ph,
                                           run_cell, scenarios_from_frame)

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "data/interim/release_long_primary.csv"
FIX = Path(__file__).parent / "data"

pytestmark = pytest.mark.skipif(not PRIMARY.exists(), reason="Dox case-study data are not distributed (see data/README.md)")


@pytest.fixture(scope="module")
def df():
    return load_release_long(PRIMARY)


@pytest.fixture(scope="module")
def scen(df):
    return scenarios_from_frame(df)


def test_primary_observation_counts(df):
    n = df[df.time_h > 0].groupby("pH").size().to_dict()
    assert n == {3.6: 9, 5.5: 9, 7.4: 10}


def test_primary_excludes_duplicated_spectra(df):
    assert not ((df.pH == 3.6) & (df.time_h == 96)).any()
    assert not ((df.pH == 5.5) & (df.time_h == 144)).any()


def test_each_ph_keeps_its_own_time_vector(df):
    times, rel = curves_by_ph(df)
    assert 96.0 not in times[3.6] and 144.0 in times[3.6]
    assert 144.0 not in times[5.5] and 96.0 in times[5.5]
    assert len(times[7.4]) == 11                                   # t = 0 plus 10 observations
    for ph in times:
        g = df[df.pH == ph]
        np.testing.assert_array_equal(times[ph], g.time_h.to_numpy(float))
        np.testing.assert_array_equal(rel[ph], g.release_pct.to_numpy(float))
    # the pH 3.6 and pH 5.5 grids differ, so a shared vector would mis-pair observations
    assert not np.array_equal(times[3.6], times[5.5])


def test_shared_time_array_is_rejected(df):
    t = df[df.pH == 3.6].time_h.values
    rel = {ph: df[df.pH == ph].release_pct.values for ph in (3.6, 5.5)}
    with pytest.raises(TypeError):
        build_scenarios(t, rel)


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        build_scenarios({3.6: np.arange(5.0)}, {3.6: np.arange(6.0)}, ph_list=(3.6,))


def test_scenarios_use_own_times(df, scen):
    assert len(scen) == 18
    for ph in (3.6, 5.5):
        g = df[df.pH == ph]
        _, fits = fit_curve(g.time_h.values, g.release_pct.values)
        for sc in (s for s in scen if s["shape_from"] == ph):
            np.testing.assert_allclose(sc["params"], list(fits[sc["true_model"]].params.values()), rtol=1e-12)
    # the pH 5.5 Higuchi scenario differs from the one the shared pH 3.6 vector would give
    g36, g55 = df[df.pH == 3.6], df[df.pH == 5.5]
    _, wrong = fit_curve(g36.time_h.values, g55.release_pct.values)
    good = next(s for s in scen if s["name"] == "Higuchi|pH5.5")
    assert not np.isclose(good["params"][0], wrong["Higuchi"].params["kH"], rtol=1e-3)


def test_primary_simulation_configuration():
    assert list(DESIGNS)[0] == "actual10" and len(DESIGNS) == 7
    np.testing.assert_array_equal(DESIGNS["actual10"], [2, 4, 6, 8, 24, 48, 72, 96, 120, 144])
    assert NSR_LEVELS == [0.03, 0.05, 0.10, 0.30]


@pytest.mark.parametrize("name,design,nsr", [("Higuchi|pH5.5", "actual10", 0.05),
                                             ("Peppas-Sahlin|pH5.5", "actual10", 0.03),
                                             ("Weibull|pH3.6", "actual10", 0.10)])
def test_cells_reproduce_manuscript_run(scen, name, design, nsr):
    exp = pd.read_csv(FIX / "expected_primary_recovery_cells.csv")
    exp = exp[(exp.scenario == name) & (exp.design == design) & np.isclose(exp.nsr, nsr)].reset_index(drop=True)
    assert len(exp) == 80
    cells = list(itertools.product(range(len(scen)), list(DESIGNS), NSR_LEVELS))
    si = next(i for i, s in enumerate(scen) if s["name"] == name)
    k = cells.index((si, design, nsr))
    got = pd.DataFrame(run_cell(scen[si], design, nsr, 80, 2026, k))
    assert (got.selected.values == exp.selected.values).all()
    assert (got.n_supported.values == exp.n_supported.values).all()
    np.testing.assert_allclose(got.w_truth.values, exp.w_truth.values, rtol=1e-6, atol=1e-9)


def test_full_run_matches_reported_recovery():
    """Checks a complete run of scripts/run_model_recovery.py when its output exists."""
    raw = ROOT / "reports/tables/model_recovery_raw.csv"
    if not raw.exists():
        pytest.skip("run scripts/run_model_recovery.py --R 80 first")
    d = pd.read_csv(raw)
    assert len(d) == 40320
    a = d[d.design == "actual10"]
    rec = (a.selected == a.true_model).groupby(a.nsr).mean()
    exp = pd.read_csv(FIX / "expected_primary_recovery_actual10.csv").set_index("nsr").recovery
    np.testing.assert_allclose(rec.sort_index().values, exp.sort_index().values, atol=1e-12)
    np.testing.assert_allclose(np.round(100 * rec.sort_index().values, 1), [63.4, 48.1, 37.6, 19.5])
