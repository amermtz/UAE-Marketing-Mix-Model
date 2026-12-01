import numpy as np
import pytest

from src.mmm_common import adstock_draws, contribution_draws, hdi, mape
from src.transforms import channel_contribution, geometric_adstock


def test_adstock_draws_match_single_series():
    rng = np.random.default_rng(0)
    x = rng.gamma(2, 10, 30)
    alphas = np.array([0.1, 0.5, 0.8])
    out = adstock_draws(x, alphas, 8)
    for i, a in enumerate(alphas):
        np.testing.assert_allclose(out[i], geometric_adstock(x, a, 8))


def test_contribution_draws_match_numpy_definition():
    x = np.random.default_rng(1).gamma(2, 20_000, 40)
    params = {
        "alpha": np.array([[0.3]]), "lam": np.array([[1.7]]), "beta": np.array([[0.05]]),
        "channel_scale": np.array([x.max()]), "target_scale": 4e6,
    }
    got = contribution_draws(x, params, 0, 8)[0]
    want = channel_contribution(x, 0.3, 1.7, 0.05 * 4e6, x.max(), 8)
    np.testing.assert_allclose(got, want)


def test_hdi_of_uniform():
    s = np.linspace(0, 1, 10001)
    lo, hi = hdi(s, 0.94)
    assert hi - lo == pytest.approx(0.94, abs=1e-3)


def test_mape():
    assert mape([100, 200], [110, 180]) == pytest.approx(0.1)
