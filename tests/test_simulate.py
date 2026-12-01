import copy
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.calendar_uae import black_friday, weekly_calendar
from src.config import channel_names, load_config
from src.simulate import simulate
from src.transforms import channel_contribution


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def sim(cfg):
    return simulate(cfg)


def test_fixed_seed_gives_identical_output(cfg):
    a, ta = simulate(cfg)
    b, tb = simulate(cfg)
    pd.testing.assert_frame_equal(a, b)
    assert ta["channels"] == tb["channels"]


def test_different_seed_changes_output(cfg):
    c = copy.deepcopy(cfg)
    c["seed"] = cfg["seed"] + 1
    a, _ = simulate(cfg)
    b, _ = simulate(c)
    assert not a["sales_aed"].equals(b["sales_aed"])


def test_shape_and_period(sim, cfg):
    df, _ = sim
    assert len(df) == 156
    assert df["week"].iloc[0] == "2023-01-02"
    assert df["week"].iloc[-1].startswith("2025-12")
    for ch in channel_names(cfg):
        assert (df[ch] >= 0).all()


def test_true_roi_hits_target(sim, cfg):
    _, truth = sim
    for name, ch in cfg["simulation"]["channels"].items():
        assert truth["channels"][name]["roi_full"] == pytest.approx(ch["target_roi"], rel=1e-9)


def test_truth_recomputes_contributions(sim, cfg):
    """truth.json holds everything needed to recompute each channel's contribution."""
    df, truth = sim
    for name in channel_names(cfg):
        t = truth["channels"][name]
        c = channel_contribution(df[name].to_numpy(float), t["decay"], t["lam"], t["beta_aed"],
                                 t["scale_aed"], truth["l_max"])
        np.testing.assert_allclose(c, truth["contributions_aed"][name], atol=0.01)


def test_channels_not_near_duplicates(sim, cfg):
    df, _ = sim
    corr = df[channel_names(cfg)].corr().to_numpy()
    off = corr[~np.eye(len(corr), dtype=bool)]
    assert np.abs(off).max() < 0.5


def test_some_zero_weeks_exist(sim):
    df, _ = sim
    assert (df[["tiktok", "snapchat", "influencers", "outdoor_radio"]] == 0).any().all()


def test_noise_is_realistic(sim):
    df, truth = sim
    ratio = df["sales_aed"] / np.array(truth["expected_sales_aed"])
    assert 0.02 < np.log(ratio).std() < 0.10


def test_black_friday_dates():
    assert black_friday(2023) == date(2023, 11, 24)
    assert black_friday(2024) == date(2024, 11, 29)
    assert black_friday(2025) == date(2025, 11, 28)


def test_ramadan_weeks_move_each_year():
    weeks = pd.date_range("2023-01-02", periods=156, freq="W-MON")
    cal = weekly_calendar(weeks)
    ram = cal["ramadan"]
    # 2025-03-03 week is fully in Ramadan (1-29 Mar 2025); 2023-03-27 week fully in Ramadan 2023
    assert ram.loc["2025-03-03"] == 1.0
    assert ram.loc["2023-03-27"] == 1.0
    assert ram.loc["2024-03-04"] == pytest.approx(0.0)
    assert ram.loc["2024-03-11"] == 1.0
    assert cal["summer_dip"].loc["2024-07-15"] == 1.0
    assert cal["white_friday"].loc["2024-11-25"] == 1.0
