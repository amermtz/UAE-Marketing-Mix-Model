"""Run the whole project end to end, in order.

    python run_pipeline.py            # Phase 1 + Phase 2 (about 5 minutes on a laptop CPU)
    python run_pipeline.py --phase1   # simulator, EDA figures, naive baseline only
    python run_pipeline.py --seeds 5  # also re-run the robustness check on 5 new seeds (slow)
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.config import ROOT


def step(title: str, module: str, *args: str) -> None:
    print(f"\n=== {title} ===", flush=True)
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase1", action="store_true")
    p.add_argument("--seeds", type=int, default=0)
    a = p.parse_args()

    step("P1.1 simulate", "src.simulate")
    step("Explainer figure", "src.explainer_figure")
    print("\n=== P1.2 EDA notebook ===", flush=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "01_eda.ipynb"], cwd=ROOT / "notebooks", check=True)
    step("P1.3 naive OLS baseline", "src.baseline_ols")
    if a.phase1:
        return
    step("P2.1-2.2 fit MMM + diagnostics", "src.fit_mmm")
    step("P2.3 recovery test", "src.recovery")
    step("P2.4 lift-test calibration", "src.lift_test")
    step("P2.5 budget optimiser", "src.optimize_budget")
    if a.seeds:
        step("Robustness across seeds", "src.seed_check", str(a.seeds))


if __name__ == "__main__":
    main()
