"""P1.3: naive baseline. OLS of weekly sales on RAW weekly spend plus controls.

No carry-over and no saturation, so each spend coefficient is read as "AED of sales per AED
of spend", that is, the channel's implied ROI. The last 13 weeks are held out.

Outputs: results/baseline_ols_roi.csv, results/baseline_ols_metrics.json, results/baseline_ols_roi.png
Run:  python -m src.baseline_ols
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.calendar_uae import EVENT_COLUMNS
from src.config import ROOT, channel_names, load_config

RESULTS = ROOT / "results"


def design_matrix(df: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    X = df[channels + ["discount_pct", "competitor_promo", *EVENT_COLUMNS]].copy()
    X["trend"] = np.arange(len(df))
    doy = pd.to_datetime(df["week"]).dt.day_of_year.to_numpy()
    X["sin_year"] = np.sin(2 * np.pi * doy / 365.25)
    X["cos_year"] = np.cos(2 * np.pi * doy / 365.25)
    return sm.add_constant(X)


def run(cfg: dict) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(ROOT / "data" / "simulated_weekly.csv")
    with open(ROOT / "data" / "truth.json") as f:
        truth = json.load(f)
    channels = channel_names(cfg)
    hold = cfg["model"]["holdout_weeks"]

    X = design_matrix(df, channels)
    y = df["sales_aed"]
    X_tr, X_te, y_tr, y_te = X.iloc[:-hold], X.iloc[-hold:], y.iloc[:-hold], y.iloc[-hold:]
    model = sm.OLS(y_tr, X_tr).fit()
    pred = model.predict(X_te)
    holdout_mape = float(np.mean(np.abs(y_te - pred) / y_te))

    ci = model.conf_int(0.05)
    rows = []
    for ch in channels:
        true_roi = truth["channels"][ch]["roi_train"]
        est = float(model.params[ch])
        rows.append({
            "channel": ch,
            "label": truth["channels"][ch]["label"],
            "true_roi": true_roi,
            "ols_roi": est,
            "ols_ci95_low": float(ci.loc[ch, 0]),
            "ols_ci95_high": float(ci.loc[ch, 1]),
            "error_pct": (est - true_roi) / true_roi,
            "abs_error_pct": abs(est - true_roi) / true_roi,
            "true_in_ols_ci": bool(ci.loc[ch, 0] <= true_roi <= ci.loc[ch, 1]),
        })
    tab = pd.DataFrame(rows)
    metrics = {
        "holdout_weeks": hold,
        "holdout_mape": holdout_mape,
        "holdout_accuracy": 1 - holdout_mape,
        "train_r2": float(model.rsquared),
        "mean_abs_roi_error_pct": float(tab["abs_error_pct"].mean()),
        "max_abs_roi_error_pct": float(tab["abs_error_pct"].max()),
        "worst_channel": tab.loc[tab["abs_error_pct"].idxmax(), "label"],
        "true_roi_in_ols_95ci": int(tab["true_in_ols_ci"].sum()),
    }
    return tab, metrics


def plot(tab: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(tab))
    ax.bar(x - 0.2, tab["true_roi"], 0.4, label="True ROI", color="crimson")
    ax.bar(x + 0.2, tab["ols_roi"], 0.4, label="Naive OLS ROI", color="grey",
           yerr=[tab["ols_roi"] - tab["ols_ci95_low"], tab["ols_ci95_high"] - tab["ols_roi"]], capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, tab["label"], rotation=15)
    ax.set_ylabel("AED of sales per AED of spend")
    ax.set_title("Naive OLS on raw spend vs the true ROI (training weeks)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    tab, metrics = run(cfg)
    RESULTS.mkdir(exist_ok=True)
    tab.round(4).to_csv(RESULTS / "baseline_ols_roi.csv", index=False)
    with open(RESULTS / "baseline_ols_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    plot(tab, RESULTS / "baseline_ols_roi.png")
    print(tab[["label", "true_roi", "ols_roi", "ols_ci95_low", "ols_ci95_high", "error_pct"]]
          .round(2).to_string(index=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
