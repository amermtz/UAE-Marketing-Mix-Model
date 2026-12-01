# PROGRESS

**Status: complete.** Phase 1 and Phase 2 are done. All Phase 2 targets are met.

## Phase 1 (midpoint)
- [x] P1.1 Repo, `config.yaml`, simulator (`src/simulate.py`) → `data/simulated_weekly.csv`, `data/truth.json`. Tests for seed reproducibility, adstock and saturation.
- [x] P1.2 EDA notebook (`notebooks/01_eda.ipynb`): sales with Ramadan, Eid, White Friday, DSF and summer marked, spend, seasonality, channel correlations.
- [x] P1.3 Naive OLS baseline (`src/baseline_ols.py`): holdout accuracy 93.4%. Understates ROI on all 6 channels by 12% to 50%.
- [x] P1.4 Midpoint README.

## Phase 2
- [x] P2.1 PyMC-Marketing MMM: geometric adstock, logistic saturation, controls, yearly Fourier (order 2). Trained on weeks 1–143, last 13 held out. Priors in NOTES.md §5.
- [x] P2.2 Diagnostics: max R-hat 1.002, min ESS 2,524, 0 divergences. Posterior predictive check in `results/ppc_train.png`.
- [x] P2.3 Recovery: true ROI inside the 94% HDI for **6/6** channels, true decay inside for 6/6. Response curves in `results/response_curves.png`.
- [x] P2.4 Lift-test calibration on Snapchat (picked automatically as the widest interval): interval 66% narrower, truth still inside.
- [x] P2.5 Budget optimiser (same total, ±30%): expected +1.27% sales [+0.13%, +2.39%], true +0.59%. Streamlit app `app.py`.
- [x] P2.6 Final README and CV numbers.
- [x] Extra: robustness on 5 new seeds. Truth inside the interval for 30/30 channel fits, holdout accuracy 94.1%–96.9%.

## Results bar

| Metric | Target | Result |
|---|---|---|
| Naive OLS vs truth table | done | done (`results/baseline_ols_roi.csv`) |
| MMM holdout accuracy | ≥ 85% | 94.1% |
| True ROI in 94% CI | ≥ 5/6 | 6/6 |
| Sampler diagnostics | all pass | all pass |

## CV bullet (final)
- Built a Bayesian marketing mix model (PyMC-Marketing) that recovered the true ROI for 6 of 6 channels within its 94% credible intervals (30 of 30 across five re-simulated datasets) and forecast 13 held-out weeks with 94% accuracy. A naive regression understated channel ROI by up to 50%. A budget reallocation lifted simulated sales by 0.6% at the same total spend.

## Possible next steps (optional)
- Use a different true saturation shape (Hill) in the simulator from the one the model assumes, to test robustness to a wrong model.
- Add a time-varying channel effect, and an unobserved confounder.
- Run lift tests for two channels and compare the budget plans.
