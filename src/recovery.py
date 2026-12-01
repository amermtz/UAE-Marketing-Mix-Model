"""P2.3: does the model recover the truth?

For every channel, compare the true ROI over the training weeks with the posterior ROI and
its 94% highest-density interval (HDI). Also compare true and estimated response curves and
carry-over.

Outputs: results/roi_recovery.csv, results/recovery.json,
         results/roi_recovery.png, results/response_curves.png, results/decay_recovery.png
Run:  python -m src.recovery
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import mmm_common as mc
from src.transforms import steady_state_response


def recovery_table(params: dict, df: pd.DataFrame, train: pd.DataFrame, truth: dict, l_max: int) -> pd.DataFrame:
    rois = mc.roi_draws(train, params, l_max)
    ols_path = mc.RESULTS / "baseline_ols_roi.csv"
    ols = pd.read_csv(ols_path).set_index("channel") if ols_path.exists() else None
    rows = []
    for c, name in enumerate(params["channels"]):
        name = str(name)
        t = truth["channels"][name]
        r = rois[name]
        lo, hi = mc.hdi(r, 0.94)
        alpha = params["alpha"][:, c]
        a_lo, a_hi = mc.hdi(alpha, 0.94)
        rows.append({
            "channel": name,
            "label": t["label"],
            "true_roi": t["roi_train"],
            "est_roi_mean": float(r.mean()),
            "hdi94_low": lo,
            "hdi94_high": hi,
            "true_in_hdi": bool(lo <= t["roi_train"] <= hi),
            "abs_error_pct": float(abs(r.mean() - t["roi_train"]) / t["roi_train"]),
            "ols_roi": float(ols.loc[name, "ols_roi"]) if ols is not None else np.nan,
            "true_decay": t["decay"],
            "est_decay_mean": float(alpha.mean()),
            "decay_hdi94_low": a_lo,
            "decay_hdi94_high": a_hi,
            "true_decay_in_hdi": bool(a_lo <= t["decay"] <= a_hi),
        })
    return pd.DataFrame(rows)


def plot_roi(tab: pd.DataFrame, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(tab))[::-1]
    ax.hlines(y, tab["hdi94_low"], tab["hdi94_high"], color="tab:blue", lw=6, alpha=0.45,
              label="MMM 94% credible interval")
    ax.plot(tab["est_roi_mean"], y, "o", color="tab:blue", label="MMM posterior mean")
    ax.plot(tab["true_roi"], y, "D", color="crimson", ms=8, label="True ROI")
    if tab["ols_roi"].notna().all():
        ax.plot(tab["ols_roi"], y, "x", color="grey", ms=9, mew=2, label="Naive OLS")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y, tab["label"])
    ax.set_xlabel("ROI (AED of sales per AED of spend), training weeks")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(params: dict, df: pd.DataFrame, truth: dict, path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for c, (ax, name) in enumerate(zip(axes.flat, params["channels"])):
        name = str(name)
        t = truth["channels"][name]
        xmax = df[name].max() * 1.2
        grid = np.linspace(0, xmax, 80)
        est = mc.steady_response_draws(grid, params, c)
        lo, hi = np.percentile(est, [3, 97], axis=0)
        ax.fill_between(grid / 1e3, lo / 1e3, hi / 1e3, color="tab:blue", alpha=0.25, label="MMM 94% interval")
        ax.plot(grid / 1e3, est.mean(axis=0) / 1e3, color="tab:blue", label="MMM mean")
        true = steady_state_response(grid, t["lam"], t["beta_aed"], t["scale_aed"])
        ax.plot(grid / 1e3, true / 1e3, color="crimson", ls="--", lw=2, label="True curve")
        ax.axvline(df[name][df[name] > 0].mean() / 1e3, color="grey", lw=0.8, ls=":")
        ax.set_title(t["label"])
        ax.set_xlabel("Weekly spend (AED k)")
        ax.set_ylabel("Weekly sales from channel (AED k)")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Response curves: true vs estimated (dotted line = average spend in active weeks)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_decay(tab: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(tab))[::-1]
    ax.hlines(y, tab["decay_hdi94_low"], tab["decay_hdi94_high"], color="tab:green", lw=6, alpha=0.4,
              label="94% credible interval")
    ax.plot(tab["est_decay_mean"], y, "o", color="tab:green", label="Posterior mean")
    ax.plot(tab["true_decay"], y, "D", color="crimson", label="True decay")
    ax.set_yticks(y, tab["label"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Carry-over (share of effect that carries to next week)")
    ax.set_title("Carry-over (adstock decay) recovery")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(params_file: str = "posterior_params.npz", suffix: str = "") -> pd.DataFrame:
    cfg = mc.load_config()
    df, train, test, truth = mc.load_data(cfg)
    l_max = cfg["simulation"]["l_max"]
    params = mc.load_posterior_params(mc.RESULTS / params_file)

    tab = recovery_table(params, df, train, truth, l_max)
    tab.round(4).to_csv(mc.RESULTS / f"roi_recovery{suffix}.csv", index=False)
    n_in = int(tab["true_in_hdi"].sum())
    summary = {
        "channels_true_roi_in_94_hdi": n_in,
        "n_channels": len(tab),
        "channels_true_decay_in_94_hdi": int(tab["true_decay_in_hdi"].sum()),
        "mean_abs_roi_error_pct_mmm": float(tab["abs_error_pct"].mean()),
        "max_abs_roi_error_pct_mmm": float(tab["abs_error_pct"].max()),
    }
    if tab["ols_roi"].notna().all():
        ols_err = (tab["ols_roi"] - tab["true_roi"]).abs() / tab["true_roi"]
        summary["mean_abs_roi_error_pct_ols"] = float(ols_err.mean())
        summary["max_abs_roi_error_pct_ols"] = float(ols_err.max())
    with open(mc.RESULTS / f"recovery{suffix}.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_roi(tab, mc.RESULTS / f"roi_recovery{suffix}.png",
             f"True ROI inside the 94% credible interval for {n_in} of {len(tab)} channels")
    if not suffix:
        plot_curves(params, df, truth, mc.RESULTS / "response_curves.png")
        plot_decay(tab, mc.RESULTS / "decay_recovery.png")

    pd.set_option("display.width", 200)
    print(tab[["label", "true_roi", "est_roi_mean", "hdi94_low", "hdi94_high", "true_in_hdi",
               "true_decay", "est_decay_mean", "true_decay_in_hdi"]].round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))
    return tab


if __name__ == "__main__":
    main(*sys.argv[1:])
