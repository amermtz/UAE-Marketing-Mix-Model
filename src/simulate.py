"""Simulate three years of weekly sales and ad spend for a UAE e-commerce brand.

Every number is simulated. The true carry-over, saturation and ROI of each channel are
written to data/truth.json so the model can be checked against them later.

Run:  python -m src.simulate
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.calendar_uae import EVENT_COLUMNS, weekly_calendar
from src.config import ROOT, load_config
from src.transforms import channel_contribution, steady_state_response

# How each channel is bought. These describe the *shape* of spend, the level comes from config.
#   p_off / p_on : weekly chance of switching a flight off / back on
#   vol          : week-to-week log-volatility while on
#   boosts       : extra spend multiplier during calendar events
SPEND_STYLE = {
    "google_search": dict(p_off=0.04, p_on=0.70, vol=0.22,
                          boosts={"white_friday": 0.9, "ramadan": 0.25, "dsf": 0.20}),
    "meta": dict(p_off=0.10, p_on=0.50, vol=0.30,
                 boosts={"ramadan": 0.45, "eid_al_fitr": 0.4, "white_friday": 0.5}),
    "tiktok": dict(p_off=0.18, p_on=0.35, vol=0.35,
                   boosts={"back_to_school": 0.6, "summer_dip": 0.3}),
    "snapchat": dict(p_off=0.22, p_on=0.30, vol=0.35,
                     boosts={"eid_al_adha": 0.6, "dsf": 0.4}),
    "influencers": dict(p_off=0.45, p_on=0.20, vol=0.40,
                        boosts={"ramadan": 0.6, "back_to_school": 0.5}),
    "outdoor_radio": dict(p_off=0.12, p_on=0.12, vol=0.15,
                          boosts={"dsf": 0.7, "ramadan": 0.5}),
}


def _flighting(rng: np.random.Generator, n: int, p_off: float, p_on: float) -> np.ndarray:
    """On/off campaign flights from a two-state Markov chain."""
    on = np.empty(n, dtype=bool)
    on[0] = rng.random() < p_on / (p_on + p_off)
    for t in range(1, n):
        on[t] = (rng.random() >= p_off) if on[t - 1] else (rng.random() < p_on)
    return on


def simulate_spend(rng: np.random.Generator, cal: pd.DataFrame, channels: dict) -> pd.DataFrame:
    n = len(cal)
    out = {}
    for name, ch in channels.items():
        style = SPEND_STYLE[name]
        on = _flighting(rng, n, style["p_off"], style["p_on"])
        level = np.exp(rng.normal(0.0, style["vol"], n))
        boost = 1.0 + sum(cal[e].to_numpy() * m for e, m in style["boosts"].items())
        x = on * level * boost
        x = x * ch["mean_spend"] / x.mean()
        out[name] = np.round(x, 0)
    return pd.DataFrame(out, index=cal.index)


def simulate_controls(rng: np.random.Generator, cal: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    n = len(cal)
    discount = (
        4.0
        + rng.gamma(1.5, 1.5, n)
        + 20.0 * cal["white_friday"].to_numpy()
        + 8.0 * cal["ramadan"].to_numpy()
        + 6.0 * cal["dsf"].to_numpy()
    )
    p = cfg["competitor_promo_prob"] + 0.4 * cal["white_friday"].to_numpy()
    promo = (rng.random(n) < p).astype(int)
    return pd.DataFrame(
        {"discount_pct": np.round(np.clip(discount, 0, 50), 1), "competitor_promo": promo},
        index=cal.index,
    )


def simulate(cfg: dict) -> tuple[pd.DataFrame, dict]:
    sim = cfg["simulation"]
    rng = np.random.default_rng(cfg["seed"])
    dates = pd.date_range(sim["start_date"], periods=sim["n_weeks"], freq="W-MON")
    cal = weekly_calendar(dates)
    channels = sim["channels"]
    l_max = sim["l_max"]

    spend = simulate_spend(rng, cal, channels)
    controls = simulate_controls(rng, cal, sim["controls"])

    # ---- base sales (no advertising)
    t = np.arange(len(dates))
    doy = dates.day_of_year.to_numpy()
    b = sim["base"]
    base = (
        b["intercept"]
        + b["trend_per_week"] * t
        + b["yearly_sin"] * np.sin(2 * np.pi * doy / 365.25)
        + b["yearly_cos"] * np.cos(2 * np.pi * doy / 365.25)
    )
    event_part = sum(sim["events"][e] * cal[e].to_numpy() for e in EVENT_COLUMNS)
    c = sim["controls"]
    control_part = (
        c["discount_effect_per_pct"] * controls["discount_pct"].to_numpy()
        + c["competitor_promo_effect"] * controls["competitor_promo"].to_numpy()
    )

    # ---- media: solve beta so the full-period ROI equals the target ROI
    truth_channels = {}
    contrib = {}
    hold = cfg["model"]["holdout_weeks"]
    for name, ch in channels.items():
        x = spend[name].to_numpy()
        scale = float(x.max())
        shape = channel_contribution(x, ch["decay"], ch["lam"], 1.0, scale, l_max)
        beta = ch["target_roi"] * x.sum() / shape.sum()
        cc = beta * shape
        contrib[name] = cc
        mean_x = float(x.mean())
        eps = 1.0
        mroi = float(
            (steady_state_response(mean_x + eps, ch["lam"], beta, scale)
             - steady_state_response(mean_x, ch["lam"], beta, scale)) / eps
        )
        truth_channels[name] = {
            "label": ch["label"],
            "decay": ch["decay"],
            "lam": ch["lam"],
            "beta_aed": float(beta),
            "scale_aed": scale,
            "roi_full": float(cc.sum() / x.sum()),
            "roi_train": float(cc[:-hold].sum() / x[:-hold].sum()),
            "roi_holdout": float(cc[-hold:].sum() / x[-hold:].sum()) if x[-hold:].sum() > 0 else None,
            "total_spend_aed": float(x.sum()),
            "total_contribution_aed": float(cc.sum()),
            "marginal_roi_at_mean_spend": mroi,
        }

    media_part = sum(contrib.values())
    mean_sales = base + event_part + control_part + media_part
    sigma = sim["noise_sigma"]
    noise = np.exp(rng.normal(-0.5 * sigma**2, sigma, len(dates)))
    sales = mean_sales * noise

    df = pd.DataFrame({"week": dates.strftime("%Y-%m-%d"), "sales_aed": np.round(sales, 0)})
    df = pd.concat([df, spend.reset_index(drop=True), controls.reset_index(drop=True),
                    cal.reset_index(drop=True).round(4)], axis=1)

    truth = {
        "note": "SIMULATED data. True parameters used to generate data/simulated_weekly.csv.",
        "seed": cfg["seed"],
        "n_weeks": sim["n_weeks"],
        "holdout_weeks": hold,
        "l_max": l_max,
        "noise_sigma": sigma,
        "formulas": {
            "adstock": "geometric, normalised: a[t] = sum_k decay**k * x[t-k] / sum_k decay**k, k<l_max",
            "saturation": "logistic: s(u) = (1-exp(-lam*u))/(1+exp(-lam*u)), u = a/scale_aed",
            "contribution": "beta_aed * s(adstock(spend)/scale_aed)",
            "roi": "sum(contribution)/sum(spend) over the stated window",
        },
        "base": sim["base"],
        "events": sim["events"],
        "controls": {k: v for k, v in sim["controls"].items() if k != "competitor_promo_prob"},
        "channels": truth_channels,
        "media_share_of_sales": float(media_part.sum() / mean_sales.sum()),
        "base_components": {
            "baseline_aed": base.round(2).tolist(),
            "events_aed": np.asarray(event_part).round(2).tolist(),
            "controls_aed": control_part.round(2).tolist(),
        },
        "contributions_aed": {k: v.round(2).tolist() for k, v in contrib.items()},
        "expected_sales_aed": mean_sales.round(2).tolist(),
    }
    return df, truth


def main() -> None:
    cfg = load_config()
    df, truth = simulate(cfg)
    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    df.to_csv(data_dir / "simulated_weekly.csv", index=False)
    with open(data_dir / "truth.json", "w") as f:
        json.dump(truth, f, indent=2)
    print(f"Wrote {len(df)} weeks to data/simulated_weekly.csv")
    print(f"Media share of sales: {truth['media_share_of_sales']:.1%}")
    for k, v in truth["channels"].items():
        print(f"  {v['label']:<14} ROI full {v['roi_full']:.2f}  train {v['roi_train']:.2f}  "
              f"mROI {v['marginal_roi_at_mean_spend']:.2f}")


if __name__ == "__main__":
    main()
