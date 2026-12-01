# DEVLOG

## 2026-11-30 — Phase 1

**Environment.** Windows 11, Python 3.12.10, plain `venv` (no conda/WSL). PyTensor found no C++
compiler (`g++ not available`), so sampling uses the NumPyro (JAX) NUTS backend
(`nuts_sampler="numpyro"`). That needs no compiler and fits the model in about a minute on a CPU.

**Simulator (P1.1).**
- 156 weeks starting Monday 2 Jan 2023. Every parameter is in `config.yaml`.
- Spend per channel comes from a two-state on/off Markov chain (flighting), times log-normal
  week-to-week variation, times channel-specific event boosts, then rescaled to the
  configured mean. Each channel boosts in *different* events (Search on White Friday, TikTok
  for back-to-school, Snapchat on Eid al-Adha, Outdoor for DSF), so channels are not
  near-duplicates. The largest pairwise correlation is 0.11.
- True contributions: `beta × logistic(lam × adstock(spend) / max_spend)`. `beta` is solved so
  the full-period ROI equals the target ROI in the config. The truth file stores everything
  needed to recompute contributions. A test checks this.
- Calendar: real UAE Ramadan and Eid dates for 2023–2025. White Friday is the Black Friday week.
  DSF uses the stylised 15 Dec – 31 Jan window from the brief. Each feature is the share of a
  week's days inside the event.
- Noise: log-normal, σ = 0.05, mean-corrected.
- Media drives 30.9% of simulated sales.

**EDA (P1.2).** Ramadan's bump moves earlier each year, as expected. White Friday is the biggest
week every year. July–August are soft.

**Naive OLS (P1.3).** OLS on same-week raw spend, controls, calendar, trend and one yearly
harmonic. Holdout accuracy 93.4%. But the ROI is understated for **every** channel (−12% to −50%,
worst for Snapchat), and the 95% CI misses the truth for 2 of 6. Lesson: a decent forecast does
not mean a correct attribution.

## 2026-11-30 — Phase 2

**Prototype.** First fit with PyMC-Marketing's default priors. The default adstock prior
Beta(1, 3) pulled Outdoor/Radio's decay to ~0.2 (truth 0.7). I changed it to Beta(2, 2), which
assumes nothing about which channels are slow. Decided *before* comparing ROI to truth.

**Final model (P2.1).**
- `MMM(GeometricAdstock(l_max=8), LogisticSaturation(), yearly_seasonality=2)` with controls:
  discount %, competitor promo, 7 calendar features and a linear trend.
- Saturation `beta` prior: HalfNormal(σ = 2 × spend share), which is standard practice and uses spend only.
- Priors are justified in NOTES.md §5.
- 4 chains × 1,500 draws, 1,500 tune, target_accept 0.95.

**Diagnostics (P2.2).** Max R-hat 1.002, min ESS 2,524 (bulk 2,938), 0 divergences. Train R² 0.82,
train MAPE 3.9% (simulated noise is ~5%, so the model is not overfitting). 98% of training weeks
fall inside the 94% predictive interval.

**Holdout.** Weeks 144–156 forecast with carry-over from week 143: MAPE 5.9% → **accuracy 94.1%**.
12 of 13 weeks fall inside the 94% interval, including White Friday 2025.

**Recovery (P2.3).** True ROI inside the 94% HDI for **6 of 6**, true decay inside for 6 of 6.
Point errors are still sizeable: 27% mean absolute error. Meta is overstated (3.1 vs 2.0) and
Search understated (1.9 vs 2.8), but both intervals cover the truth. Search spend is
always on and rises in event weeks, so it competes with the calendar features for credit.
That is a real identification problem, not a bug.

**Lift test (P2.4).** The channel was picked automatically by the widest relative ROI interval
(no truth used): Snapchat. Simulated geo test: at the active-week spend of AED 71.6k, +50% spend
→ true weekly lift AED 41.8k, measured 41.1k (±10% s.e.). Refit with
`add_lift_test_measurements`. Snapchat's 94% interval went from 0.16–2.60 to **0.91–1.74 (66%
narrower)**, mean 1.30 vs truth 1.20. All 6 channels still covered, diagnostics still pass.
(Outdoor's true decay 0.70 now falls just outside its decay interval. Its ROI is still covered.)

**Optimiser (P2.5).** The plan uses the calibrated posterior, the last 52 weeks, the same total
and ±30% per channel. The model says: Meta and TikTok +30%, Snapchat, Influencers and Outdoor −30%,
Search −1%. Expected +1.27% sales [94% HDI +0.13%, +2.39%], P(gain) = 99%.
- Scored on the **true** curves: **+0.59%**. A real gain, about half of what the model
  promised, because Meta is overrated.
- The true-optimal ("oracle") plan gives +1.13%, so the model's plan captures 52% of the
  attainable gain. The oracle would have *raised* Search. The model's understated Search ROI
  costs it here.

**Robustness.** Re-simulated with 5 new seeds (same truth parameters, new spend, controls and
noise) and refitted without the lift test. True ROI in the 94% HDI: 6/6 on every seed (30/30).
Holdout accuracy 94.1%, 95.7%, 96.2%, 96.6%, 96.9%. One seed had 1 divergence out of 6,000 draws.
All other diagnostics pass. So the headline is not luck of one seed.

**Things I did NOT do (to keep the test fair).**
- No priors were set from `truth.json`.
- The noise level and the number of weeks were not changed after seeing results. The
  "if below target" steps in the brief were not needed.

**App.** `streamlit run app.py`: sliders per channel. It shows the expected change with its 94% interval
and the true change. A button loads the optimised plan. Smoke-tested headless with
`streamlit.testing`.
