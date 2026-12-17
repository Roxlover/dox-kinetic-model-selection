import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.kinetics_v2 import fit_curve, load_release_long, _clean_curve, MODEL_ORDER
from src.simulation.fastfit import fit_rss, N_PARAMS, rank_models

DATA = Path(__file__).resolve().parents[1] / "data/interim/release_long_primary.csv"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="Dox case-study data are not distributed (see data/README.md)")


@pytest.mark.parametrize("ph", [3.6, 5.5, 7.4])
@pytest.mark.parametrize("model", MODEL_ORDER)
def test_fast_rss_not_worse_than_reference(ph, model):
    df = load_release_long(DATA)
    g = df[df.pH == ph]
    t, y = _clean_curve(g.time_h.values, g.release_pct.values)
    _, fits = fit_curve(g.time_h.values, g.release_pct.values, models=[model])
    slow = fits[model].rss
    fast = fit_rss(model, t, y)
    assert fast <= slow * (1 + 1e-3) + 1e-9


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_parameter_counts_agree(model):
    df = load_release_long(DATA)
    g = df[df.pH == 3.6]
    _, fits = fit_curve(g.time_h.values, g.release_pct.values, models=[model])
    assert fits[model].k_params == N_PARAMS[model]


def test_time_unit_does_not_change_ranking():
    """Rescaling time (hours -> minutes) must not change model selection."""
    df = load_release_long(DATA)
    g = df[df.pH == 5.5]
    t, y = _clean_curve(g.time_h.values, g.release_pct.values)
    n1, a1, _ = rank_models(t, y)
    n2, a2, _ = rank_models(t * 60.0, y)
    assert np.allclose(a1, a2, atol=1e-6)


def test_identity_transform_changes_nothing():
    import numpy as np
    from src.simulation.fastfit import fit_rss
    from src.features.kinetics_v2 import MODEL_ORDER
    t = np.array([2, 4, 6, 8, 24, 48, 72, 96, 120, 144.0]); y = 8 * (1 - np.exp(-t / 60)) + 0.1 * np.sin(t)
    for m in MODEL_ORDER:
        assert np.isclose(fit_rss(m, t, y, np.eye(t.size)), fit_rss(m, t, y), rtol=1e-9)


def test_diagonal_transform_is_weighted_least_squares():
    import numpy as np
    from src.simulation.fastfit import fit_rss
    t = np.array([2, 4, 6, 8, 24, 48.0]); y = np.array([0.3, 0.5, 0.8, 0.9, 2.6, 5.1]); w = 1 / np.maximum(y, 0.5)
    x = t / t.max(); a = np.sum(w**2 * x * y) / np.sum(w**2 * x * x)
    assert np.isclose(fit_rss("Zero-order", t, y, np.diag(w)), np.sum((w * (a * x - y)) ** 2))
