"""P2.4: lift-test calibration for the least certain channel.

1. Pick the channel whose ROI credible interval is widest relative to its mean (from the
   uncalibrated fit, not from the truth).
2. Simulate one geo experiment: in test regions that channel's weekly spend is raised from its
   usual active-week level x by delta_x. The measured weekly sales lift is the TRUE lift plus
   10% measurement noise. (A real geo test reports exactly these four numbers.)
3. Refit the same MMM with that measurement as an extra likelihood term and compare the
   channel's ROI interval before and after.

Outputs: results/lift_test.json, results/lift_test_measurement.csv,
         results/posterior_params_calibrated.npz, results/roi_recovery_calibrated.csv,
         results/lift_test_tightening.png
Run (after fit_mmm and recovery):  python -m src.lift_test
"""

from __future__ import annotations

import json

from src import mmm_common as mc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import fit_mmm, recovery
from src.transforms import steady_state_response


def pick_channel(cfg: dict) -> str:
    if cfg["lift_test"]["channel"]:
        return cfg["lift_test"]["channel"]
    tab = pd.read_csv(mc.RESULTS / "roi_recovery.csv")
    rel_width = (tab["hdi94_high"] - tab["hdi94_low"]) / tab["est_roi_mean"]
    return str(tab.loc[rel_width.idxmax(), "channel"])


def simulate_lift(cfg: dict, df: pd.DataFrame, truth: dict, channel: str) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"] + 7)
    t = truth["channels"][channel]
    active = df.loc[df[channel] > 0, channel]
    x = float(active.mean())
    delta_x = float(cfg["lift_test"]["delta_share"] * x)
    true_lift = float(
        steady_state_response(x + delta_x, t["lam"], t["beta_aed"], t["scale_aed"])
        - steady_state_response(x, t["lam"], t["beta_aed"], t["scale_aed"])
    )
    sigma = cfg["lift_test"]["noise_share"] * true_lift
    measured = true_lift + rng.normal(0, sigma)
    return pd.DataFrame([{
        "channel": channel, "x": x, "delta_x": delta_x, "delta_y": measured, "sigma": sigma,
        "true_delta_y": true_lift,
    }])


def main() -> dict:
    cfg = mc.load_config()
    df, train, test, truth = mc.load_data(cfg)
    l_max = cfg["simulation"]["l_max"]
    channel = pick_channel(cfg)
    lift = simulate_lift(cfg, df, truth, channel)
    lift.round(2).to_csv(mc.RESULTS / "lift_test_measurement.csv", index=False)
    print("Lift test:\n", lift.round(1).to_string(index=False))

    mmm = fit_mmm.build_mmm(cfg, train)
    mmm.build_model(fit_mmm.X_of(train, cfg), train["sales_aed"])
    mmm.add_lift_test_measurements(lift[["channel", "x", "delta_x", "delta_y", "sigma"]])
    assert "lift_measurements" in mmm.model.named_vars, "lift test was not added to the model"
    fit_mmm.fit(mmm, train, cfg, cfg["seed"])
    assert "lift_measurements" in mmm.model.named_vars, "fit rebuilt the model without the lift test"

    params = mc.save_posterior_params(mmm, mc.RESULTS / "posterior_params_calibrated.npz")
    diag, _ = fit_mmm.diagnostics(mmm)

    before = pd.read_csv(mc.RESULTS / "roi_recovery.csv").set_index("channel")
    after = recovery.main("posterior_params_calibrated.npz", "_calibrated").set_index("channel")

    b, a = before.loc[channel], after.loc[channel]
    w_b, w_a = b.hdi94_high - b.hdi94_low, a.hdi94_high - a.hdi94_low
    out = {
        "channel": channel,
        "label": truth["channels"][channel]["label"],
        "true_roi": float(b.true_roi),
        "before": {"mean": float(b.est_roi_mean), "hdi94": [float(b.hdi94_low), float(b.hdi94_high)],
                   "width": float(w_b)},
        "after": {"mean": float(a.est_roi_mean), "hdi94": [float(a.hdi94_low), float(a.hdi94_high)],
                  "width": float(w_a)},
        "interval_width_reduction": float(1 - w_a / w_b),
        "true_in_hdi_after": bool(a.true_in_hdi),
        "channels_true_roi_in_94_hdi_after": int(after["true_in_hdi"].sum()),
        "diagnostics_calibrated": diag,
    }
    with open(mc.RESULTS / "lift_test.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    # ---- picture: the channel's ROI posterior before and after
    p0 = mc.load_posterior_params(mc.RESULTS / "posterior_params.npz")
    c = list(map(str, params["channels"])).index(channel)
    r0 = mc.roi_draws(train, p0, l_max)[channel]
    r1 = mc.roi_draws(train, params, l_max)[channel]
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(min(r0.min(), r1.min()), max(np.percentile(r0, 99.5), r1.max()), 70)
    ax.hist(r0, bins=bins, density=True, alpha=0.45, color="grey", label=f"Before (94% width {w_b:.2f})")
    ax.hist(r1, bins=bins, density=True, alpha=0.6, color="tab:blue", label=f"With lift test (94% width {w_a:.2f})")
    ax.axvline(out["true_roi"], color="crimson", lw=2, ls="--", label=f"True ROI {out['true_roi']:.2f}")
    ax.set_xlabel(f"{out['label']} ROI")
    ax.set_yticks([])
    ax.set_title(f"{out['label']}: one geo lift test narrows the ROI interval by {out['interval_width_reduction']:.0%}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(mc.RESULTS / "lift_test_tightening.png", dpi=130)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
