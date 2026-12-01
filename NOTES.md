# Notes: the ideas behind this project

All data in this project is simulated. These notes explain the concepts in plain words.

## 1. Carry-over (adstock) and diminishing returns (saturation)

![Adstock and saturation](results/adstock_saturation_explainer.png)

**Carry-over (adstock).** An ad does not only work in the week it runs. People see a billboard on
Sheikh Zayed Road on Monday and buy on the weekend, or the week after. With *geometric* adstock a
share of the effect, the **decay**, carries into the next week, then decay² into the week after,
and so on. In this project the effect is spread over 8 weeks and the weights are scaled to add up
to 1, so carry-over only changes *when* sales happen, not how many in total.
Search has low decay (0.15: people search when they are ready to buy). Outdoor/Radio has high
decay (0.70: slow brand building).

**Saturation (diminishing returns).** The first AED 10k on a channel reaches new people. The next
AED 10k mostly reaches the same people again. A *logistic* curve captures this: the response
rises almost in a straight line at low spend and flattens out at high spend. Its `lam`
parameter sets how quickly it flattens, and `beta` is the largest weekly effect the channel can
ever have.

A channel's weekly sales contribution is `beta × saturation(adstock(spend))`.

## 2. Why the naive regression gets ROI wrong

`src/baseline_ols.py` regresses weekly sales on the *same week's* raw spend (plus controls).
Every channel's ROI comes out **too low** (12% to 50% below the truth):

- **It ignores carry-over.** Part of each week's spend pays off in later weeks. The regression
  only credits the same week, so that later effect is lost, or shows up as noise. The longer a
  channel's carry-over, the more it loses. Snapchat's estimate is 50% too low.
- **It assumes straight lines.** One coefficient per channel means "every extra AED earns the
  same". With saturation, heavy weeks earn less per AED than light weeks. A straight line
  through those points is flatter than the true average return.
- **Spend moves with the calendar.** Brands spend more in Ramadan and on White Friday, when
  sales would be high anyway. A regression that does not model the calendar well blames or
  credits the wrong thing. This baseline does include the calendar features, which helps.

The baseline still **forecasts** decently (holdout accuracy 93%). A model can predict total sales
well and still get the *split* between channels badly wrong. That is why this project tests
recovery of the true ROI, not just forecast accuracy.

## 3. Credible interval vs confidence interval

- A **94% credible interval** (Bayesian) is a statement about the quantity itself: *"given the data
  and the model's assumptions, there is a 94% probability that Meta's ROI lies between 1.3 and
  5.2."* This is how most people intuitively read any interval.
- A **95% confidence interval** (frequentist, like the OLS intervals) is a statement about the
  *procedure*: *"if we repeated the whole experiment many times, 95% of the intervals built this
  way would contain the true value."* For any single interval you cannot say there is a 95%
  chance the truth is inside it. Either it is or it is not.

In practice they are often similar in width. The Bayesian version also lets us state things
like "a 99% chance that the reallocation increases sales", which is what a budget owner wants.
We report the **highest-density interval (HDI)**: the narrowest range that holds 94% of the
posterior.

## 4. Why a simulation with known truth is a fair test, and its limits

**Why fair.** With real data nobody knows each channel's true ROI, so you cannot tell a good MMM
from a confident but wrong one. With simulated data the answer key (`data/truth.json`) is fixed
*before* the model sees any data. The model never reads the truth file. We only compare against
it afterwards. Every modelling choice (priors, features) is set from general marketing knowledge
and recorded in DEVLOG.md. A robustness check also refits on 5 freshly simulated datasets
(`src/seed_check.py`) to show the result is not luck of one seed.

**Limits.** This is a *best case* for the model:
- The simulator uses the **same functional forms** as the model (geometric adstock, logistic
  saturation). Real carry-over and saturation curves have unknown shapes.
- Real data has things this simulation does not: unmeasured confounders (word of mouth, PR,
  stock-outs), changing creative quality, channel effects that drift over time, competitor
  spend we cannot see, and data errors.
- The noise here is clean log-normal noise at 5%. Real noise is lumpier.

So a model that **fails** on this simulation would certainly fail on real data. A model that
**passes** has cleared a necessary bar, not a sufficient one. On real data, lift tests (section
6) are the main way to anchor it.

## 5. Priors (and why)

Spend and sales are scaled by their maximum (PyMC-Marketing's default), so priors are on that scale.

| Parameter | Prior | Reason |
|---|---|---|
| Carry-over `alpha` (per channel) | Beta(2, 2) | Centred on 0.5 with most mass between 0.1 and 0.9. We do not assume digital is short and outdoor is long. The data has to show it. The library default Beta(1, 3) pulls every decay towards 0.25. In the first prototype it pushed Outdoor/Radio's decay down to 0.2. |
| Saturation `lam` (per channel) | Gamma(3, 1) | Library default. Mean 3, allowing anything from nearly linear to strongly saturating within the observed spend range. |
| Saturation `beta` (per channel) | HalfNormal(σ = 2 × the channel's share of spend) | A standard MMM practice: before seeing sales, assume a channel's maximum effect grows with the budget the brand gives it. It stays weak: the HalfNormal allows effects several times larger. This uses only spend, which a real analyst knows, and never the true effects. |
| Intercept | Normal(0.5, 0.5) | Base sales somewhere between 0 and the maximum week. |
| Controls (discount, competitor promo, calendar events, trend) | Normal(0, 0.5) | Weakly informative on the scaled target. Signs are not forced. |
| Fourier seasonality (order 2) | Laplace(0, 0.2) | Shrinks seasonal terms that the event features already explain. |
| Noise σ | HalfNormal(0.2) | Weekly noise up to roughly 20% of peak sales. |

Calendar effects (Ramadan, Eid al-Fitr, Eid al-Adha, White Friday, DSF, back-to-school, summer)
are given to the model as features: the share of each week's days inside the event. A real
UAE analyst knows these dates, so this is fair. Their sizes are learned from the data.

## 6. Lift-test calibration

A geo lift test runs extra spend on one channel in some regions and measures the extra sales
against matched control regions. It reports: "at a spend of `x` per week, adding `delta_x` raised
weekly sales by `delta_y`, with a standard error of `sigma`". PyMC-Marketing adds this as a
second likelihood term. The channel's saturation curve must also pass through that measured
lift. Observational data says *which combinations* of decay, curvature and size fit the sales.
The experiment pins down the curve directly, so the interval narrows.

## 7. How the budget optimiser decides

1. Take the last 52 weeks of actual spend per channel. The plan multiplies each channel's
   weekly spend by one number (0.7 to 1.3), so the flighting pattern stays and only the level
   moves. The **total budget is unchanged**.
2. For any plan, compute total sales from media over those 52 weeks, with carry-over and
   saturation, under the posterior. The objective is the **posterior average**, which
   averages over the model's uncertainty instead of trusting one best guess.
3. A constrained optimiser (SLSQP) finds the multipliers with the largest objective. In effect
   it moves money from channels where the **marginal** return (the next AED) is lowest to where
   it is highest, until the ±30% limits bind or the marginal returns are equal.
4. The chosen plan is then scored on **every posterior draw**. That gives the expected sales
   change, a 94% interval and the probability that the change is positive. Because this is a
   simulation, it is also scored on the **true** curves, and compared with the best plan the
   truth would allow (the "oracle" plan).
