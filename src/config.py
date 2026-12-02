"""Constants, paths and run modes shared by every notebook and script."""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]           # repository root
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"                        # tables (.csv)
FIG_DIR = RESULTS_DIR / "figures"                     # figures (.png, 200 dpi)
MODEL_DIR = RESULTS_DIR / "models"                    # saved trained models

CFD_CSV = DATA_DIR / "COMPILED_AIRFOIL_DATA.csv"      # local copy of the kanakaero data
CFD_URL = ("https://raw.githubusercontent.com/kanakaero/Dataset-of-Aerodynamic-and-Geometric-"
           "Coefficients-of-Airfoils/refs/heads/main/Final%20Results/COMPILED%20AIRFOIL%20DATA.csv")
XFOIL_CSV = DATA_DIR / "XFOIL_AIRFOIL_DATA_Re1e5.csv"  # our XFOIL run for the same airfoils (optional)

# ----------------------------------------------------------------------------- data
CST = [f"CST Coeff {i}" for i in range(1, 9)]        # 8 shape coefficients (1-4 lower, 5-8 upper surface)
FEATS = CST + ["AoA"]                                 # model inputs
TARGETS = ["Cl", "logCD"]                             # model outputs: lift coefficient, log10 drag coefficient

# noisy-polar flag thresholds (fixed before any modelling)
BAD_FRAC = 0.25   # a polar is noisy if more than 25% of its points are "bad" ...
TOL_CL = 0.06     # ... where bad = more than 0.06 off a robust cubic fit in CL
TOL_CD = 0.08     # ... or more than 0.08 off in log10 CD
DROP = 0.05       # a polar is also noisy if CL drops by more than 0.05 more than once

# ----------------------------------------------------------------------------- physics
SLOPE_FLOOR = 0.06    # PINN penalty floor on dCL/dalpha, per degree (thin-airfoil value is 0.11)
ALPHA_RANGE = (-4.0, 8.0)   # angle-of-attack range of the data, degrees (collocation range)

# ----------------------------------------------------------------------------- models
MODELS = ["Ridge (linear)", "Ridge (cubic features)", "Random Forest", "Gradient Boosting",
          "Neural network", "PINN (λ=0.5)"]
SHORT = {"Ridge (linear)": "Ridge\nlinear", "Ridge (cubic features)": "Ridge\ncubic",
         "Random Forest": "Random\nForest", "Gradient Boosting": "Gradient\nBoosting",
         "Neural network": "Neural\nnetwork", "PINN (λ=0.5)": "PINN\nλ=0.5"}
SLUG = {"Ridge (linear)": "ridge_linear", "Ridge (cubic features)": "ridge_cubic",
        "Random Forest": "random_forest", "Gradient Boosting": "gradient_boosting",
        "Neural network": "neural_network", "PINN (λ=0.5)": "pinn"}

# ----------------------------------------------------------------------------- run modes
# "full" reproduces the reported numbers; "quick" is a fast demo with the same code.
MODES = {
    "full":  dict(seeds=[0, 1, 2, 3, 4], epochs=250, lams=[0.0, 0.5, 5.0], n_ens=5, learning_curve=True),
    "quick": dict(seeds=[0, 1],          epochs=80,  lams=[0.0, 5.0],      n_ens=3, learning_curve=False),
}


def mode(name="full"):
    """Settings for a run mode: seeds, NN epochs, PINN weights, ensemble size, learning curve on/off."""
    if name not in MODES:
        raise ValueError(f"RUN_MODE must be one of {list(MODES)}, got {name!r}")
    return dict(MODES[name], name=name)


def ensure_dirs(results_dir=None):
    """Create the output folders; returns (results_dir, fig_dir, model_dir)."""
    r = Path(results_dir) if results_dir else RESULTS_DIR
    f, m = r / "figures", r / "models"
    for p in (r, f, m):
        p.mkdir(parents=True, exist_ok=True)
    return r, f, m
