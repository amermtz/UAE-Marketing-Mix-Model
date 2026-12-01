"""Robustness check: is the headline result luck of one random seed?

Re-simulates the data with other seeds (same true parameters, new random spend, controls and
noise), refits the same MMM, and records holdout accuracy and ROI recovery for each.
No lift test is used here.

Output: results/seed_check.csv, results/seed_check.json
Run:  python -m src.seed_check [n_seeds]
"""

from __future__ import annotations

import copy
import json
import sys

from src import mmm_common as mc

import numpy as np
import pandas as pd

from src import fit_mmm
from src.simulate import simulate


def run_seed(cfg: dict, seed: int) -> dict:
    c = copy.deepcopy(cfg)
    c["seed"] = seed
    df, truth = simulate(c)
    df["week"] = pd.to_datetime(df["week"])
    df["trend"] = np.arange(len(df)) / len(df)
    hold = c["model"]["holdout_weeks"]
    train, test = df.iloc[:-hold].copy(), df.iloc[-hold:].copy()

    mmm = fit_mmm.fit(fit_mmm.build_mmm(c, train), train, c, seed)
    diag, _ = fit_mmm.diagnostics(mmm)
    y_te = fit_mmm.predictive(mmm, fit_mmm.X_of(test, c), True, seed)
    acc = 1 - mc.mape(test["sales_aed"], y_te.mean(axis=0))

    params = mc.save_posterior_params(mmm, mc.RESULTS / "_seed_tmp.npz")
    rois = mc.roi_draws(train, params, c["simulation"]["l_max"])
    inside, errs = 0, []
    for ch, r in rois.items():
        lo, hi = mc.hdi(r)
        true = truth["channels"][ch]["roi_train"]
        inside += lo <= true <= hi
        errs.append(abs(r.mean() - true) / true)
    return {
        "seed": seed,
        "holdout_accuracy": acc,
        "roi_in_94_hdi": int(inside),
        "mean_abs_roi_error_pct": float(np.mean(errs)),
        "r_hat_max": diag["r_hat_max"],
        "ess_min": min(diag["ess_bulk_min"], diag["ess_tail_min"]),
        "divergences": diag["divergences"],
        "diagnostics_pass": diag["all_pass"],
    }


def main(n: int = 5) -> None:
    cfg = mc.load_config()
    seeds = [cfg["seed"] + 1000 * (i + 1) for i in range(int(n))]
    rows = []
    for s in seeds:
        r = run_seed(cfg, s)
        print(r, flush=True)
        rows.append(r)
        pd.DataFrame(rows).to_csv(mc.RESULTS / "seed_check.csv", index=False)
    (mc.RESULTS / "_seed_tmp.npz").unlink(missing_ok=True)
    tab = pd.DataFrame(rows)
    summary = {
        "seeds": seeds,
        "holdout_accuracy_mean": float(tab["holdout_accuracy"].mean()),
        "holdout_accuracy_min": float(tab["holdout_accuracy"].min()),
        "roi_in_hdi_total": f"{int(tab['roi_in_94_hdi'].sum())} of {6 * len(tab)}",
        "roi_in_hdi_min_per_seed": int(tab["roi_in_94_hdi"].min()),
        "all_diagnostics_pass": bool(tab["diagnostics_pass"].all()),
    }
    with open(mc.RESULTS / "seed_check.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
