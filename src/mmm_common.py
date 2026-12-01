"""Shared helpers for the Phase 2 scripts: data loading, feature lists and posterior maths."""

from __future__ import annotations

import json
import os

# JAX must see several CPU devices before it is imported so the 4 chains run in parallel.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")  # no C++ compiler on this machine; silence the warning

import numpy as np
import pandas as pd

from src.calendar_uae import EVENT_COLUMNS
from src.config import ROOT, channel_names, load_config

RESULTS = ROOT / "results"
CONTROL_COLUMNS = ["discount_pct", "competitor_promo", *EVENT_COLUMNS, "trend"]


def load_data(cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return (all weeks, train, holdout, truth)."""
    cfg = cfg or load_config()
    df = pd.read_csv(ROOT / "data" / "simulated_weekly.csv", parse_dates=["week"])
    df["trend"] = np.arange(len(df)) / len(df)
    hold = cfg["model"]["holdout_weeks"]
    with open(ROOT / "data" / "truth.json") as f:
        truth = json.load(f)
    return df, df.iloc[:-hold].copy(), df.iloc[-hold:].copy(), truth


def hdi(samples: np.ndarray, prob: float = 0.94) -> tuple[float, float]:
    """Highest-density interval of a 1-D sample."""
    s = np.sort(np.asarray(samples))
    n = len(s)
    k = int(np.floor(prob * n))
    widths = s[k:] - s[: n - k]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + k])


def mape(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(actual - predicted) / np.abs(actual)))


# ---------------------------------------------------------------- posterior parameter maths
def save_posterior_params(mmm, path) -> dict:
    """Flatten the media parameters (chain x draw -> sample) and the scales into an .npz."""
    post = mmm.idata.posterior
    scales = mmm.get_scales_as_xarray()
    chans = [str(c) for c in post["channel"].values]

    def flat(name):
        v = post[name].transpose("chain", "draw", "channel").values
        return v.reshape(-1, v.shape[-1])

    params = {
        "channels": np.array(chans),
        "alpha": flat("adstock_alpha"),
        "lam": flat("saturation_lam"),
        "beta": flat("saturation_beta"),
        "channel_scale": scales["channel_scale"].sel(channel=chans).values.astype(float),
        "target_scale": float(scales["target_scale"].values),
    }
    np.savez(path, **params)
    return params


def load_posterior_params(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def adstock_draws(x: np.ndarray, alpha: np.ndarray, l_max: int) -> np.ndarray:
    """Normalised geometric adstock of one spend series for many alpha draws -> (draws, T)."""
    k = np.arange(l_max)
    w = alpha[:, None] ** k[None, :]
    w = w / w.sum(axis=1, keepdims=True)
    T = len(x)
    out = np.zeros((len(alpha), T))
    for j in range(l_max):
        if j == 0:
            out += w[:, [0]] * x[None, :]
        else:
            out[:, j:] += w[:, [j]] * x[None, :-j]
    return out


def contribution_draws(x: np.ndarray, params: dict, c: int, l_max: int) -> np.ndarray:
    """Posterior draws of one channel's weekly contribution in AED -> (draws, T)."""
    a = adstock_draws(np.asarray(x, float) / params["channel_scale"][c], params["alpha"][:, c], l_max)
    lam = params["lam"][:, [c]]
    sat = (1 - np.exp(-lam * a)) / (1 + np.exp(-lam * a))
    return params["target_scale"] * params["beta"][:, [c]] * sat


def steady_response_draws(weekly_spend: np.ndarray, params: dict, c: int) -> np.ndarray:
    """Posterior draws of weekly sales from a constant weekly spend -> (draws, len(spend))."""
    u = np.asarray(weekly_spend, float)[None, :] / params["channel_scale"][c]
    lam = params["lam"][:, [c]]
    sat = (1 - np.exp(-lam * u)) / (1 + np.exp(-lam * u))
    return params["target_scale"] * params["beta"][:, [c]] * sat


def roi_draws(df_window: pd.DataFrame, params: dict, l_max: int, full_df: pd.DataFrame | None = None,
              start: int | None = None) -> dict[str, np.ndarray]:
    """ROI draws per channel over a window.

    If full_df and start are given, carry-over from weeks before the window is included.
    """
    out = {}
    for c, name in enumerate(params["channels"]):
        name = str(name)
        if full_df is not None and start is not None:
            x = full_df[name].to_numpy(float)
            contrib = contribution_draws(x, params, c, l_max)[:, start:start + len(df_window)]
        else:
            contrib = contribution_draws(df_window[name].to_numpy(float), params, c, l_max)
        out[name] = contrib.sum(axis=1) / df_window[name].sum()
    return out


__all__ = [
    "RESULTS", "CONTROL_COLUMNS", "load_data", "hdi", "mape", "save_posterior_params",
    "load_posterior_params", "adstock_draws", "contribution_draws", "steady_response_draws",
    "roi_draws", "channel_names", "load_config",
]
