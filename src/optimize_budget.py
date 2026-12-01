"""P2.5: reallocate the same total budget, each channel within +/-30%.

Plan: one multiplier per channel applied to its weekly spend over the last 52 weeks (so the
flighting pattern is kept, only the level moves). The total spend is unchanged.
Objective: the posterior-mean sales from media over those 52 weeks (carry-over included).
The chosen plan is then scored on every posterior draw (uncertainty) and, because this is a
simulation, also on the TRUE curves.

Outputs: results/budget_plan.csv, results/budget_optimization.json, results/budget_plan.png
Run:  python -m src.optimize_budget
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import mmm_common as mc
from src.transforms import channel_contribution


def posterior_file() -> str:
    calibrated = mc.RESULTS / "posterior_params_calibrated.npz"
    return calibrated.name if calibrated.exists() else "posterior_params.npz"


def window_contribution(df: pd.DataFrame, mult: np.ndarray, params: dict, l_max: int, start: int) -> np.ndarray:
    """Posterior draws of total media sales in weeks [start:] when each channel's spend there is scaled."""
    total = 0.0
    for c, name in enumerate(params["channels"]):
        x = df[str(name)].to_numpy(float).copy()
        x[start:] *= mult[c]
        total = total + mc.contribution_draws(x, params, c, l_max)[:, start:].sum(axis=1)
    return total


def true_window_contribution(df: pd.DataFrame, mult: np.ndarray, truth: dict, channels, l_max: int, start: int) -> float:
    total = 0.0
    for c, name in enumerate(channels):
        t = truth["channels"][name]
        x = df[name].to_numpy(float).copy()
        x[start:] *= mult[c]
        total += channel_contribution(x, t["decay"], t["lam"], t["beta_aed"], t["scale_aed"], l_max)[start:].sum()
    return float(total)


def subsample(params: dict, n: int, seed: int) -> dict:
    idx = np.random.default_rng(seed).choice(len(params["alpha"]), size=min(n, len(params["alpha"])), replace=False)
    return {k: (v[idx] if k in ("alpha", "lam", "beta") else v) for k, v in params.items()}


def optimise(df, params, l_max, start, bound, seed) -> np.ndarray:
    channels = [str(c) for c in params["channels"]]
    spend = df[channels].iloc[start:].sum().to_numpy(float)
    p_small = subsample(params, 600, seed)
    base = window_contribution(df, np.ones(len(channels)), p_small, l_max, start).mean()

    def neg(m):
        return -window_contribution(df, m, p_small, l_max, start).mean() / base

    cons = [{"type": "eq", "fun": lambda m: (m * spend).sum() / spend.sum() - 1.0}]
    res = minimize(neg, np.ones(len(channels)), method="SLSQP",
                   bounds=[(1 - bound, 1 + bound)] * len(channels), constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 300})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def optimise_truth(df, truth, channels, l_max, start, bound) -> np.ndarray:
    """The best plan if the true curves were known (only possible in a simulation)."""
    spend = df[channels].iloc[start:].sum().to_numpy(float)
    base = true_window_contribution(df, np.ones(len(channels)), truth, channels, l_max, start)
    cons = [{"type": "eq", "fun": lambda m: (m * spend).sum() / spend.sum() - 1.0}]
    res = minimize(lambda m: -true_window_contribution(df, m, truth, channels, l_max, start) / base,
                   np.ones(len(channels)), method="SLSQP", bounds=[(1 - bound, 1 + bound)] * len(channels),
                   constraints=cons, options={"ftol": 1e-12, "maxiter": 300})
    return res.x


def main() -> dict:
    cfg = mc.load_config()
    df, train, test, truth = mc.load_data(cfg)
    l_max = cfg["simulation"]["l_max"]
    pfile = posterior_file()
    params = mc.load_posterior_params(mc.RESULTS / pfile)
    channels = [str(c) for c in params["channels"]]
    window = cfg["optimizer"]["window_weeks"]
    start = len(df) - window
    bound = cfg["optimizer"]["bound"]

    mult = optimise(df, params, l_max, start, bound, cfg["seed"])
    ones = np.ones(len(channels))

    sales_window = float(df["sales_aed"].iloc[start:].sum())
    gain_draws = window_contribution(df, mult, params, l_max, start) - window_contribution(df, ones, params, l_max, start)
    lo, hi = mc.hdi(gain_draws, 0.94)
    true_gain = (true_window_contribution(df, mult, truth, channels, l_max, start)
                 - true_window_contribution(df, ones, truth, channels, l_max, start))

    best = optimise_truth(df, truth, channels, l_max, start, bound)
    best_gain = (true_window_contribution(df, best, truth, channels, l_max, start)
                 - true_window_contribution(df, ones, truth, channels, l_max, start))

    spend = df[channels].iloc[start:].sum()
    plan = pd.DataFrame({
        "channel": channels,
        "label": [truth["channels"][c]["label"] for c in channels],
        "current_spend_aed": spend.to_numpy().round(0),
        "optimal_spend_aed": (spend.to_numpy() * mult).round(0),
        "change_pct": mult - 1,
        "oracle_change_pct": best - 1,
    })
    plan.round(4).to_csv(mc.RESULTS / "budget_plan.csv", index=False)

    out = {
        "posterior_used": pfile,
        "window_weeks": window,
        "bound": bound,
        "total_spend_aed": float(spend.sum()),
        "total_spend_after_aed": float((spend.to_numpy() * mult).sum()),
        "sales_in_window_aed": sales_window,
        "expected_gain_aed": float(gain_draws.mean()),
        "expected_gain_hdi94_aed": [lo, hi],
        "expected_gain_pct_of_sales": float(gain_draws.mean() / sales_window),
        "expected_gain_pct_hdi94": [lo / sales_window, hi / sales_window],
        "prob_gain_positive": float((gain_draws > 0).mean()),
        "true_gain_aed": true_gain,
        "true_gain_pct_of_sales": true_gain / sales_window,
        "oracle_gain_pct_of_sales": best_gain / sales_window,
        "share_of_oracle_gain_captured": true_gain / best_gain,
        "multipliers": dict(zip(channels, mult.round(4).tolist())),
    }
    with open(mc.RESULTS / "budget_optimization.json", "w") as f:
        json.dump(out, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.arange(len(plan))
    axes[0].bar(x - 0.2, plan["current_spend_aed"] / 1e6, 0.4, label="Current", color="grey")
    axes[0].bar(x + 0.2, plan["optimal_spend_aed"] / 1e6, 0.4, label="Optimised", color="tab:green")
    for i, ch in enumerate(plan["change_pct"]):
        axes[0].text(i + 0.2, plan["optimal_spend_aed"].iloc[i] / 1e6, f"{ch:+.0%}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, plan["label"], rotation=15)
    axes[0].set_ylabel("Spend over 52 weeks (AED m)")
    axes[0].set_title("Same total budget, each channel within ±30%")
    axes[0].legend()
    axes[1].hist(gain_draws / sales_window * 100, bins=60, color="tab:green", alpha=0.6, density=True)
    axes[1].axvline(out["expected_gain_pct_of_sales"] * 100, color="tab:green", lw=2, label="Model expected")
    axes[1].axvline(out["true_gain_pct_of_sales"] * 100, color="crimson", ls="--", lw=2, label="True (simulation)")
    axes[1].set_xlabel("Sales change over 52 weeks (%)")
    axes[1].set_yticks([])
    axes[1].set_title("Expected sales change, with uncertainty")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(mc.RESULTS / "budget_plan.png", dpi=130)
    plt.close(fig)

    print(plan.round(3).to_string(index=False))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
