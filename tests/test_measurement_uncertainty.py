"""Data selection of scripts/run_measurement_uncertainty.py (default vs --primary). No workbook needed."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audit.raw_audit import calibration_stats

_spec = importlib.util.spec_from_file_location("run_mu", ROOT / "scripts/run_measurement_uncertainty.py")
mu = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mu)

PPM = np.array([0.0, 5.0, 10.0, 25.0, 40.0, 50.0])
ABS = np.array([0.0, 0.09, 0.17, 0.43, 0.70, 0.86])


def _points():
    rows = []
    for ph in (3.6, 5.5, 7.4):
        for t in (0, 2, 4, 6, 8, 24, 48, 72, 96, 120, 144):
            rows.append(dict(pH=ph, time=float(t), A480_author=0.01, A480_alt=0.01))
    return pd.DataFrame(rows)


def test_default_calibration_keeps_all_rows():
    ppm, a = mu.select_calibration(PPM, ABS, primary=False)
    assert ppm.tolist() == PPM.tolist() and a.tolist() == ABS.tolist()


def test_primary_calibration_drops_only_origin_row():
    ppm, a = mu.select_calibration(PPM, ABS, primary=True)
    assert ppm.tolist() == [5.0, 10.0, 25.0, 40.0, 50.0]
    # the dropped (0,0) row does not move the through-origin slope but changes its SE (n - 1 degrees of freedom)
    full, five = calibration_stats(PPM, ABS), calibration_stats(ppm, a)
    assert full.loc[0, "slope"] == pytest.approx(five.loc[0, "slope"])
    assert full.loc[0, "slope_se"] != pytest.approx(five.loc[0, "slope_se"])


def test_default_points_unchanged():
    pts = _points()
    out, excluded = mu.select_points(pts, primary=False)
    assert out.equals(pts) and excluded == []


def test_primary_points_exclude_duplicates_only():
    pts = _points()
    out, excluded = mu.select_points(pts, primary=True)
    assert excluded == [dict(pH=3.6, time_h=96.0), dict(pH=5.5, time_h=144.0)]
    n = out[out.time > 0].groupby("pH").size().to_dict()
    assert n == {3.6: 9, 5.5: 9, 7.4: 10}
    assert not ((out.pH == 3.6) & (out.time == 96)).any()
    assert not ((out.pH == 5.5) & (out.time == 144)).any()
    assert ((out.pH == 7.4) & (out.time == 96)).any() and ((out.pH == 5.5) & (out.time == 96)).any()
