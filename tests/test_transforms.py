import numpy as np
import pytest

from src.transforms import (
    channel_contribution,
    geometric_adstock,
    geometric_weights,
    logistic_saturation,
    steady_state_response,
)


def test_weights_normalised_and_decreasing():
    w = geometric_weights(0.6, 8)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(np.diff(w) < 0)


def test_zero_decay_is_identity():
    x = np.array([0, 10, 0, 5, 0, 0], float)
    np.testing.assert_allclose(geometric_adstock(x, 0.0, 4), x)


def test_single_pulse_spreads_with_geometric_weights():
    x = np.zeros(10)
    x[2] = 100.0
    out = geometric_adstock(x, 0.5, 4, normalize=False)
    np.testing.assert_allclose(out[2:6], [100, 50, 25, 12.5])
    assert out[:2].sum() == 0 and out[6:].sum() == 0


def test_normalised_adstock_preserves_total_when_window_fits():
    x = np.zeros(20)
    x[3] = 70.0
    out = geometric_adstock(x, 0.7, 6)
    assert out.sum() == pytest.approx(70.0)


def test_constant_spend_reaches_steady_state():
    x = np.full(30, 40.0)
    out = geometric_adstock(x, 0.5, 8)
    assert out[-1] == pytest.approx(40.0)
    assert out[0] < out[-1]


def test_higher_decay_carries_more_into_later_weeks():
    x = np.zeros(12)
    x[0] = 1.0
    low = geometric_adstock(x, 0.1, 8)
    high = geometric_adstock(x, 0.8, 8)
    assert high[3] > low[3]


def test_invalid_alpha_rejected():
    with pytest.raises(ValueError):
        geometric_weights(1.0, 4)


def test_saturation_zero_monotone_bounded():
    u = np.linspace(0, 20, 200)
    s = logistic_saturation(u, 1.5)
    assert s[0] == 0
    assert np.all(np.diff(s) > 0)
    assert s.max() < 1.0


def test_saturation_diminishing_returns():
    u = np.array([0.0, 0.5, 1.0, 1.5])
    gains = np.diff(logistic_saturation(u, 2.0))
    assert np.all(np.diff(gains) < 0)


def test_larger_lam_saturates_sooner():
    assert logistic_saturation(1.0, 3.0) > logistic_saturation(1.0, 1.0)


def test_contribution_matches_steady_state_for_constant_spend():
    x = np.full(40, 50_000.0)
    c = channel_contribution(x, 0.4, 2.0, 1e6, 100_000.0, 8)
    assert c[-1] == pytest.approx(steady_state_response(50_000.0, 2.0, 1e6, 100_000.0))
