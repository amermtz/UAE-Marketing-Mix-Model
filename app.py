"""Streamlit what-if page for the simulated UAE marketing mix model.

Move each channel's budget (+/-30%) and see the model's expected change in sales over the last
52 weeks, with its 94% credible interval, and (because this is a simulation) the true change.

Run:  streamlit run app.py   (after the pipeline has produced results/)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src import mmm_common as mc
from src.optimize_budget import posterior_file, subsample, true_window_contribution, window_contribution

st.set_page_config(page_title="UAE MMM what-if (simulated)", layout="wide")


@st.cache_data
def load():
    cfg = mc.load_config()
    df, _, _, truth = mc.load_data(cfg)
    params = mc.load_posterior_params(mc.RESULTS / posterior_file())
    params = subsample(params, 2000, cfg["seed"])
    plan_path = mc.RESULTS / "budget_optimization.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    return cfg, df, truth, params, plan


cfg, df, truth, params, plan = load()
channels = [str(c) for c in params["channels"]]
labels = {c: truth["channels"][c]["label"] for c in channels}
l_max = cfg["simulation"]["l_max"]
window = cfg["optimizer"]["window_weeks"]
start = len(df) - window
bound = int(cfg["optimizer"]["bound"] * 100)
spend = df[channels].iloc[start:].sum()
sales_window = float(df["sales_aed"].iloc[start:].sum())

st.title("What if we moved the ad budget?")
st.caption("All data is **simulated** (a fictional UAE e-commerce brand). Model: PyMC-Marketing MMM, "
           f"posterior `{posterior_file()}`. Window: last {window} weeks.")

for c in channels:
    st.session_state.setdefault(f"s_{c}", 0)

c1, c2 = st.columns([1, 1])
if c1.button("Reset to current plan"):
    for c in channels:
        st.session_state[f"s_{c}"] = 0
if plan and c2.button("Load optimised plan"):
    for c in channels:
        st.session_state[f"s_{c}"] = int(round((plan["multipliers"][c] - 1) * 100))

left, right = st.columns([1, 1.3])
with left:
    st.subheader("Budget change per channel")
    pct = {c: st.slider(labels[c], -bound, bound, step=1, key=f"s_{c}", format="%d%%") for c in channels}

mult = np.array([1 + pct[c] / 100 for c in channels])
new_total = float((spend.to_numpy() * mult).sum())
old_total = float(spend.sum())

ones = np.ones(len(channels))
gain = window_contribution(df, mult, params, l_max, start) - window_contribution(df, ones, params, l_max, start)
lo, hi = mc.hdi(gain, 0.94)
true_gain = (true_window_contribution(df, mult, truth, channels, l_max, start)
             - true_window_contribution(df, ones, truth, channels, l_max, start))
spend_change = new_total - old_total

with right:
    st.subheader("Result over the 52 weeks")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total spend change", f"AED {spend_change / 1e6:+.2f}m", f"{spend_change / old_total:+.1%}")
    m2.metric("Expected sales change (model)", f"AED {gain.mean() / 1e6:+.2f}m", f"{gain.mean() / sales_window:+.2%}")
    m3.metric("True sales change (simulation)", f"AED {true_gain / 1e6:+.2f}m", f"{true_gain / sales_window:+.2%}")
    st.write(f"94% credible interval for the sales change: **AED {lo / 1e6:+.2f}m to {hi / 1e6:+.2f}m** "
             f"({lo / sales_window:+.2%} to {hi / sales_window:+.2%}). "
             f"Chance the change is positive: **{(gain > 0).mean():.0%}**.")
    if abs(spend_change) / old_total > 0.001:
        st.info("The total budget changed. Compare like with like: the optimiser keeps the total fixed.")
    hist = np.histogram(gain / sales_window * 100, bins=40)
    st.bar_chart(pd.DataFrame({"draws": hist[0]}, index=np.round(hist[1][:-1], 2)), x_label="Sales change (%)",
                 y_label="Posterior draws")

st.subheader("Spend by channel (AED, 52 weeks)")
st.dataframe(pd.DataFrame({
    "Channel": [labels[c] for c in channels],
    "Current": spend.to_numpy().round(0),
    "New": (spend.to_numpy() * mult).round(0),
    "Change": [f"{pct[c]:+d}%" for c in channels],
}), hide_index=True, width="stretch")
