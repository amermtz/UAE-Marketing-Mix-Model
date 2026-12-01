"""P2.1-P2.2: fit the Bayesian MMM (PyMC-Marketing) on weeks 1-143 and check it.

Outputs (results/):
  posterior_params.npz        media parameter draws + scales (used by recovery, optimiser, app)
  diagnostics.json            R-hat, ESS, divergences
  holdout_predictions.csv     last 13 weeks: actual vs predicted with 94% interval
  metrics.json                holdout MAPE / accuracy, in-sample fit
  ppc_train.png, holdout_forecast.png

Run:  python -m src.fit_mmm
"""

from __future__ import annotations

import json
import time
import warnings

from src import mmm_common as mc  # sets JAX / PyTensor env vars first

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymc_extras.prior import Prior
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

MEDIA_VARS = ["adstock_alpha", "saturation_lam", "saturation_beta"]


def build_mmm(cfg: dict, train: pd.DataFrame) -> MMM:
    """The model specification. Priors are explained in NOTES.md (section 'Priors')."""
    channels = mc.channel_names(cfg)
    spend_share = train[channels].sum() / train[channels].to_numpy().sum()
    # Maximum effect of a channel scales with the budget the brand puts behind it.
    beta_sigma = (2.0 * spend_share).to_numpy()

    adstock = GeometricAdstock(
        l_max=cfg["simulation"]["l_max"],
        priors={"alpha": Prior("Beta", alpha=2, beta=2, dims="channel")},
    )
    saturation = LogisticSaturation(
        priors={
            "lam": Prior("Gamma", alpha=3, beta=1, dims="channel"),
            "beta": Prior("HalfNormal", sigma=beta_sigma, dims="channel"),
        }
    )
    model_config = {
        "intercept": Prior("Normal", mu=0.5, sigma=0.5),
        "gamma_control": Prior("Normal", mu=0, sigma=0.5, dims="control"),
        "gamma_fourier": Prior("Laplace", mu=0, b=0.2, dims="fourier_mode"),
        "likelihood": Prior("Normal", sigma=Prior("HalfNormal", sigma=0.2), dims="date"),
    }
    m = cfg["model"]
    return MMM(
        date_column="week",
        channel_columns=channels,
        control_columns=mc.CONTROL_COLUMNS,
        target_column="sales_aed",
        adstock=adstock,
        saturation=saturation,
        yearly_seasonality=m["yearly_seasonality"],
        model_config=model_config,
        sampler_config={
            "chains": m["chains"],
            "draws": m["draws"],
            "tune": m["tune"],
            "target_accept": m["target_accept"],
            "nuts_sampler": m["sampler"],
        },
    )


def X_of(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return df[["week", *mc.channel_names(cfg), *mc.CONTROL_COLUMNS]]


def fit(mmm: MMM, train: pd.DataFrame, cfg: dict, seed: int) -> MMM:
    t0 = time.time()
    mmm.fit(X_of(train, cfg), train["sales_aed"], random_seed=seed, progressbar=False)
    print(f"Sampling took {time.time() - t0:.0f}s")
    return mmm


def diagnostics(mmm: MMM) -> dict:
    post = mmm.idata.posterior
    free = [v for v in ["intercept_contribution", "gamma_control", "gamma_fourier", "y_sigma", *MEDIA_VARS]
            if v in post]
    summ = az.summary(mmm.idata, var_names=free)
    div = int(mmm.idata.sample_stats["diverging"].sum())
    d = {
        "r_hat_max": float(summ["r_hat"].max()),
        "ess_bulk_min": float(summ["ess_bulk"].min()),
        "ess_tail_min": float(summ["ess_tail"].min()),
        "divergences": div,
        "n_parameters": int(len(summ)),
        "n_draws_total": int(post.sizes["chain"] * post.sizes["draw"]),
    }
    d["pass_r_hat"] = d["r_hat_max"] < 1.01
    d["pass_ess"] = min(d["ess_bulk_min"], d["ess_tail_min"]) > 400
    d["pass_divergences"] = div == 0
    d["all_pass"] = d["pass_r_hat"] and d["pass_ess"] and d["pass_divergences"]
    return d, summ


def predictive(mmm: MMM, X: pd.DataFrame, out_of_sample: bool, seed: int) -> np.ndarray:
    """Posterior predictive draws in AED -> (samples, weeks)."""
    pp = mmm.sample_posterior_predictive(
        X, extend_idata=False, include_last_observations=out_of_sample, random_seed=seed,
        progressbar=False,
    )
    y = pp["y"].transpose("sample", "date").values
    return y * float(mmm.get_scales_as_xarray()["target_scale"].values)


def band_plot(ax, dates, draws, actual, color, label):
    lo, hi = np.percentile(draws, [3, 97], axis=0)
    ax.fill_between(dates, lo, hi, color=color, alpha=0.25, label="94% predictive interval")
    ax.plot(dates, draws.mean(axis=0), color=color, lw=1.6, label=label)
    ax.plot(dates, actual, color="black", lw=1.0, marker="o", ms=2.5, label="Actual (simulated)")


def main(tag: str = "") -> dict:
    cfg = mc.load_config()
    df, train, test, truth = mc.load_data(cfg)
    mc.RESULTS.mkdir(exist_ok=True)
    seed = cfg["seed"]

    mmm = fit(build_mmm(cfg, train), train, cfg, seed)
    params = mc.save_posterior_params(mmm, mc.RESULTS / "posterior_params.npz")

    diag, summ = diagnostics(mmm)
    summ.to_csv(mc.RESULTS / "posterior_summary.csv")
    with open(mc.RESULTS / "diagnostics.json", "w") as f:
        json.dump(diag, f, indent=2)
    print("Diagnostics:", json.dumps(diag))

    # ---- posterior predictive check on the training weeks
    y_tr = predictive(mmm, X_of(train, cfg), False, seed)
    # ---- out-of-sample forecast for the last 13 weeks (carry-over from week 143 included)
    y_te = predictive(mmm, X_of(test, cfg), True, seed)

    te_mean = y_te.mean(axis=0)
    lo, hi = np.percentile(y_te, [3, 97], axis=0)
    hold = pd.DataFrame({
        "week": test["week"].dt.strftime("%Y-%m-%d").to_numpy(),
        "actual_aed": test["sales_aed"].to_numpy(),
        "predicted_aed": te_mean.round(0),
        "lower_94": lo.round(0),
        "upper_94": hi.round(0),
    })
    hold["abs_pct_error"] = (hold["predicted_aed"] - hold["actual_aed"]).abs() / hold["actual_aed"]
    hold.to_csv(mc.RESULTS / "holdout_predictions.csv", index=False)

    holdout_mape = mc.mape(test["sales_aed"], te_mean)
    train_mape = mc.mape(train["sales_aed"], y_tr.mean(axis=0))
    ss_res = ((train["sales_aed"] - y_tr.mean(axis=0)) ** 2).sum()
    ss_tot = ((train["sales_aed"] - train["sales_aed"].mean()) ** 2).sum()
    metrics = {
        "holdout_weeks": len(test),
        "holdout_mape": holdout_mape,
        "holdout_accuracy": 1 - holdout_mape,
        "holdout_interval_coverage_94": float(((hold.actual_aed >= lo) & (hold.actual_aed <= hi)).mean()),
        "train_mape": train_mape,
        "train_r2": float(1 - ss_res / ss_tot),
        "train_interval_coverage_94": float(
            ((train["sales_aed"].to_numpy() >= np.percentile(y_tr, 3, axis=0))
             & (train["sales_aed"].to_numpy() <= np.percentile(y_tr, 97, axis=0))).mean()
        ),
    }
    with open(mc.RESULTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics:", json.dumps(metrics, indent=2))

    # ---- plots
    fig, ax = plt.subplots(figsize=(12, 4.5))
    band_plot(ax, train["week"], y_tr, train["sales_aed"], "tab:blue", "Posterior predictive mean")
    ax.set_title(f"Posterior predictive check, training weeks 1-{len(train)} (R² {metrics['train_r2']:.3f})")
    ax.set_ylabel("Weekly sales (AED)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(mc.RESULTS / "ppc_train.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    recent = df.iloc[-40:]
    ax.plot(recent["week"], recent["sales_aed"], color="grey", lw=1, label="History")
    band_plot(ax, test["week"], y_te, test["sales_aed"], "tab:orange", "Forecast mean")
    ax.axvline(test["week"].iloc[0], color="k", ls="--", lw=0.8)
    ax.set_title(f"Held-out last {len(test)} weeks: MAPE {holdout_mape:.1%}, accuracy {1 - holdout_mape:.1%}")
    ax.set_ylabel("Weekly sales (AED)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(mc.RESULTS / "holdout_forecast.png", dpi=130)
    plt.close(fig)

    return {"diagnostics": diag, "metrics": metrics, "params": params}


if __name__ == "__main__":
    main()
