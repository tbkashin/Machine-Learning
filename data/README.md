# Data

## `COMPILED_AIRFOIL_DATA.csv` (5 MB, included)
CFD lift and drag coefficients for 2,946 airfoil polars (1,915 unique shapes) at angles of attack from −4° to 8°,
Re = 10⁵ (OpenFOAM, Spalart–Allmaras turbulence model). Each airfoil is described by 8 CST shape coefficients.

* Source: kanakaero, *Dataset of Aerodynamic and Geometric Coefficients of Airfoils*,
  https://github.com/kanakaero/Dataset-of-Aerodynamic-and-Geometric-Coefficients-of-Airfoils
  (file `Final Results/COMPILED AIRFOIL DATA.csv`)
* Columns: `Filename`, `AoA` (deg), `CST Coeff 1` … `CST Coeff 8` (1–4 lower surface, 5–8 upper surface), `Cl`, `Cd`
* If this file is missing, `src/data.py` downloads it from the URL above automatically.

## `XFOIL_AIRFOIL_DATA_Re1e5.csv` (optional, not included)
Our XFOIL results for the same airfoils (Re = 10⁵, Ncrit = 9), used only by the XFOIL-vs-CFD comparison in
notebook 6. Regenerate it with `src/xfoil.py` (set `REGENERATE_XFOIL = True` in notebook 6; Linux/Colab, about 20–40
minutes), or place a copy here.
