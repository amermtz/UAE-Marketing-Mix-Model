"""Picture for NOTES.md: what carry-over (adstock) and diminishing returns (saturation) look like.

Run:  python -m src.explainer_figure
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ROOT
from src.transforms import geometric_adstock, logistic_saturation


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    weeks = np.arange(12)
    x = np.zeros(12)
    x[1] = 100
    ax = axes[0]
    ax.bar(weeks, x, color="lightgrey", label="Spend (one burst in week 1)")
    for a, col in [(0.15, "tab:blue"), (0.5, "tab:orange"), (0.7, "tab:red")]:
        ax.plot(weeks, geometric_adstock(x, a, 8), marker="o", color=col, label=f"Effect, decay {a}")
    ax.set_xlabel("Week")
    ax.set_ylabel("Units")
    ax.set_title("Carry-over (adstock): the effect of one week's spend\nspreads into later weeks")
    ax.legend(fontsize=8)

    u = np.linspace(0, 2.5, 200)
    ax = axes[1]
    for lam, col in [(0.8, "tab:blue"), (1.8, "tab:orange"), (3.0, "tab:red")]:
        ax.plot(u, logistic_saturation(u, lam), color=col, label=f"lam = {lam}")
    ax.annotate("first AED buys a lot", xy=(0.2, logistic_saturation(0.2, 3.0)), xytext=(0.5, 0.25),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.annotate("extra AED buys little", xy=(2.0, logistic_saturation(2.0, 3.0)), xytext=(1.2, 0.7),
                arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.set_xlabel("Spend (relative to the channel's largest week)")
    ax.set_ylabel("Share of the channel's maximum effect")
    ax.set_title("Saturation: diminishing returns as spend rises")
    ax.legend(fontsize=8)

    fig.tight_layout()
    (ROOT / "results").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "adstock_saturation_explainer.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
