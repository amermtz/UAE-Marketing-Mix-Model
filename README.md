# UAE Marketing Mix Model (simulated data)

> **Every number in this repository is simulated.** There is no real company, and no real sales or ad spend.
> The data comes from `src/simulate.py` with a fixed seed. The *true* effect of every channel is saved in
> `data/truth.json`, so we can check whether the model recovers it.

A Bayesian marketing mix model (PyMC-Marketing) for a fictional UAE e-commerce brand: 156 weeks
(Jan 2023 to Dec 2025), six ad channels, and UAE seasons (Ramadan, Eid, White Friday, DSF,
back-to-school, the summer dip). Real MMM projects can never check their answers. This one can.

**Status: complete** (Phase 1 and Phase 2 done)

## Results

| Metric | Target | Result |
|---|---|---|
| MMM holdout accuracy, last 13 weeks (1 − MAPE) | ≥ 85% | **94.1%** (MAPE 5.9%) |
| True ROI inside the 94% credible interval | ≥ 5 of 6 | **6 of 6** channels |
| Sampler diagnostics (R-hat < 1.01, ESS > 400, 0 divergences) | all pass | **all pass** (max R-hat 1.002, min ESS 2,524, 0 divergences) |
| Naive OLS baseline vs truth | reported | understates ROI on **every** channel, by up to **50%** |
| Robustness: 5 new simulated datasets | — | true ROI inside the interval in **30 of 30** channel fits; accuracy **94.1%–96.9%** |
| Lift-test calibration (Snapchat) | — | ROI interval **66% narrower**, truth still inside |
| Budget reallocation (same total, ±30% per channel) | — | model expects **+1.27%** sales (94% CI +0.13% to +2.39%); the **true** gain is **+0.59%** |

![ROI recovery](results/roi_recovery.png)

### Naive OLS vs Bayesian MMM vs truth (ROI, training weeks)

| Channel | True ROI | Naive OLS | MMM mean | MMM 94% interval | Truth inside? |
|---|---|---|---|---|---|
| Google Search | 2.81 | 1.95 (−30%) | 1.87 | 0.61 – 3.04 | yes |
| Meta | 2.00 | 1.11 (−44%) | 3.12 | 1.33 – 5.15 | yes |
| TikTok | 1.59 | 1.16 (−27%) | 2.09 | 1.02 – 3.30 | yes |
| Snapchat | 1.20 | 0.60 (−50%) | 1.41 | 0.16 – 2.60 | yes |
| Influencers | 1.72 | 1.06 (−39%) | 1.57 | 1.14 – 1.99 | yes |
| Outdoor/Radio | 0.88 | 0.77 (−12%) | 0.75 | 0.21 – 1.31 | yes |

**How to read this honestly.**
- OLS is biased: it understates every channel, because it cannot see carry-over. Its 95%
  confidence intervals miss the truth for 2 of 6 channels.
- The MMM is not biased in one direction, and its intervals contain the truth for 6 of 6.
- The MMM's *point* estimates are still off by 27% on average. Meta, for example, is
  overstated. With 143 weeks of observational data, several channels' intervals stay wide. That
  is the real lesson of MMM: report the interval, not the point.
- One lift test cut Snapchat's interval from 0.16–2.60 to **0.91–1.74**
  ([lift_test_tightening.png](results/lift_test_tightening.png)).

### Forecast on 13 held-out weeks

![Holdout forecast](results/holdout_forecast.png)

12 of the 13 actual weeks fall inside the 94% predictive interval. That includes White Friday 2025,
which the model never saw.

### Response curves: true vs estimated

![Response curves](results/response_curves.png)

### Budget reallocation

![Budget plan](results/budget_plan.png)

Keeping total spend at AED 21.3m over the last 52 weeks, the optimiser moves money into Meta and
TikTok (+30% each) and takes it from Snapchat, Influencers and Outdoor/Radio (−30% each).
- The model's posterior says sales rise by 1.27%, with a 99% chance of a gain.
- Scored on the true curves, sales rise by **0.59%** (AED 0.88m). That is a real gain, but
  smaller than the model expected, because the model overrates Meta.
- The best plan possible with the true curves would give +1.13%. The model's plan captures 52%
  of it.

## What is in the repo

```
config.yaml               every simulation and model parameter
data/simulated_weekly.csv 156 weeks: sales, 6 channels' spend, discount, competitor promo, calendar features
data/truth.json           true decay, saturation, beta and ROI per channel, plus the true weekly contributions
src/simulate.py           simulator (fixed seed)            src/calendar_uae.py  Ramadan/Eid/WF/DSF dates
src/transforms.py         adstock + saturation in numpy     src/baseline_ols.py  naive OLS baseline
src/fit_mmm.py            PyMC-Marketing MMM, diagnostics, holdout forecast
src/recovery.py           posterior vs truth (ROI, decay, response curves)
src/lift_test.py          simulated geo lift test + recalibrated fit
src/optimize_budget.py    budget reallocation with uncertainty
src/seed_check.py         robustness on 5 new simulated datasets
notebooks/01_eda.ipynb    EDA: sales with UAE calendar, spend, seasonality, correlations
app.py                    Streamlit what-if page
NOTES.md                  adstock, saturation, credible intervals, priors, limits of simulation
results/                  all tables, JSON metrics and figures
tests/                    pytest: seed reproducibility, transforms, calendar, posterior maths
```

## Run it

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

pytest                          # 25 tests, a few seconds
python run_pipeline.py          # everything, about 5 minutes on a laptop CPU
python run_pipeline.py --phase1 # simulator, EDA and OLS baseline only
python -m src.seed_check 5      # robustness check (about 8 minutes)
streamlit run app.py            # what-if page
```

Sampling uses PyMC-Marketing with the NumPyro (JAX) NUTS sampler. That avoids needing a C++
compiler on Windows. A plain `venv` on Windows 11 was enough, with no conda or WSL.

## Simulation design (short)

- **Channels:** Google Search, Meta, TikTok, Snapchat, Influencers, Outdoor/Radio. Spend in AED,
  with on/off flighting, zero weeks (up to 74% for Influencers) and channel-specific seasonal
  boosts. The largest correlation between two channels is 0.11.
- **Truth:** geometric adstock (decay 0.15 for Search up to 0.70 for Outdoor), logistic
  saturation, true ROI from 0.9 to 2.8. Media drives 31% of sales.
- **Base sales:** trend, yearly wave, summer dip (Jul–Aug), Ramadan and Eid (real UAE dates for
  2023–2025), Eid al-Adha, White Friday, DSF, back-to-school. Controls are a discount % and a
  competitor-promo flag.
- **Noise:** multiplicative log-normal, about 5% per week.

Full details and the priors are in [NOTES.md](NOTES.md). The development log is in [DEVLOG.md](DEVLOG.md).

## Limits

The simulator uses the same adstock and saturation shapes as the model, and has no hidden
confounders. This is a best case. Passing it is necessary but not sufficient for trusting an MMM on
real data. See NOTES.md, section 4.

## License

MIT
