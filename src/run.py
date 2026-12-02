"""Command-line entry point. Run from the repository root:

    python -m src.run explore                     # dataset figures and tables (seconds)
    python -m src.run ridge --mode full           # notebook 1
    python -m src.run random_forest --mode full   # notebook 2
    python -m src.run gradient_boosting           # notebook 3
    python -m src.run nn --mode full              # notebook 4: NN, PINN, physics ablation
    python -m src.run comparison --mode full      # notebook 5: all models, every report figure
    python -m src.run extras --mode full          # notebook 6: drag models, data cleaning, XFOIL
    python -m src.run figures                     # redraw figures 1-7 from saved results and models
    python -m src.run all --mode quick            # everything, fast settings

--mode full reproduces the reported numbers; --mode quick uses 2 seeds and 80 epochs.
--out DIR writes to another folder instead of results/ (handy for a quick test run).
"""
import argparse
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")       # no windows when run from the command line

import pandas as pd  # noqa: E402

from . import pipelines  # noqa: E402
from .config import MODELS, RESULTS_DIR  # noqa: E402
from .data import load_cfd  # noqa: E402
from .models import load_model  # noqa: E402

TASKS = ["explore", "ridge", "random_forest", "gradient_boosting", "nn", "comparison", "extras", "figures", "all"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--mode", default="full", choices=["full", "quick"])
    ap.add_argument("--out", default=None, help="output folder (default: results/)")
    a = ap.parse_args(argv)

    t0 = time.time()
    d = load_cfd()
    print(f"data: {len(d)} rows, {d.Filename.nunique()} polars, {d.geom.nunique()} geometries")
    kw = dict(out_dir=a.out, show=False)
    tasks = TASKS[:7] if a.task == "all" else [a.task]
    for t in tasks:
        print(f"\n===== {t} ({a.mode}) =====")
        if t == "explore":
            pipelines.explore(d, **kw)
        elif t == "ridge":
            pipelines.single_family(d, ["Ridge (linear)", "Ridge (cubic features)"], "ridge", a.mode, **kw)
        elif t == "random_forest":
            pipelines.single_family(d, ["Random Forest"], "random_forest", a.mode, **kw)
        elif t == "gradient_boosting":
            pipelines.single_family(d, ["Gradient Boosting"], "gradient_boosting", a.mode, **kw)
        elif t == "nn":
            pipelines.neural_network(d, a.mode, **kw)
        elif t == "comparison":
            pipelines.comparison(d, a.mode, **kw)
        elif t == "extras":
            pipelines.extras(d, a.mode, **kw)
        elif t == "figures":
            r = Path(a.out) if a.out else RESULTS_DIR
            res = pd.read_csv(r / "results_main.csv")
            fitted = {n: load_model(n, r / "models", seed=0) for n in MODELS}
            pipelines.figures(d, res, fitted, sorted(res.seed.unique()), lc_path=r / "results_learning_curve.csv", **kw)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
