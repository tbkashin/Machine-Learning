"""Data loading and preprocessing, identical for every model.

* Data: the kanakaero CFD dataset (OpenFOAM, Spalart-Allmaras, Re = 1e5). Inputs are the 8 CST
  coefficients plus the angle of attack; targets are CL and log10 CD.
* Geometry key: 1,013 shapes appear twice under different file names (UIUC and AirfoilTools copies).
  Splits are made on the rounded CST tuple, so one shape is never in both training and test.
* Noise flag: a robust cubic fit is made to every polar; noisy polars are left out of training.
"""
import numpy as np
import pandas as pd

from .config import BAD_FRAC, CFD_CSV, CFD_URL, CST, DROP, TOL_CD, TOL_CL, XFOIL_CSV


# ----------------------------------------------------------------------------- geometry
def geom_key(df):
    """String key of the rounded CST coefficients: identical shapes get the same key."""
    return df[CST].round(6).astype(str).agg("|".join, axis=1)


# ----------------------------------------------------------------------------- noise flag
def robust_fit_resid(a, y, deg, iters=10, c=1.345):
    """Residuals of a robust (Huber, iteratively reweighted least squares) polynomial fit y(a)."""
    w, V = np.ones_like(y), np.vander(a, deg + 1)
    for _ in range(iters):
        coef = np.linalg.lstsq(V * w[:, None] ** .5, y * w ** .5, rcond=None)[0]
        r = y - V @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9      # robust scale (MAD)
        u = np.abs(r) / (c * s)
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))       # Huber weights
    return r


def flag_noise(d, bad_frac=BAD_FRAC):
    """True for every row whose polar is noisy (see config for the thresholds)."""
    noisy = {}
    for name, g in d.groupby("Filename"):
        g = g.sort_values("AoA")
        a = g.AoA.values.astype(float)
        deg = 3 if len(g) >= 6 else max(1, len(g) - 2)
        bad = ((np.abs(robust_fit_resid(a, g.Cl.values, deg)) > TOL_CL) |
               (np.abs(robust_fit_resid(a, g.logCD.values, deg)) > TOL_CD))
        noisy[name] = (bad.mean() > bad_frac) or ((np.diff(g.Cl.values) < -DROP).sum() > 1)
    return d.Filename.map(noisy).values


# ----------------------------------------------------------------------------- loading
def load_cfd(path=None):
    """Load the CFD data and add logCD, the geometry id `geom` and the `clean` flag.

    Uses data/COMPILED_AIRFOIL_DATA.csv if present, otherwise downloads it from the
    kanakaero GitHub repository.
    """
    src = path or (CFD_CSV if CFD_CSV.exists() else CFD_URL)
    d = pd.read_csv(src)
    d.columns = d.columns.str.strip()
    d["logCD"] = np.log10(d.Cd)
    d["key"] = geom_key(d)
    d["geom"] = pd.factorize(d.key)[0]
    d["clean"] = ~flag_noise(d)
    return d


def load_xfoil(cfd, path=XFOIL_CSV):
    """Load our XFOIL data and give each row the geometry id of the matching CFD airfoil.

    Keeps alpha in [-4, 8] (rounded to whole degrees, the CFD grid) and one polar per geometry.
    """
    geom_of = dict(zip(cfd.key, cfd.geom))
    x = pd.read_csv(path).dropna(subset=["AoA", "Cl", "Cd"])
    x = x[(x.AoA >= -4) & (x.AoA <= 8) & (x.Cd > 0)].copy()
    x["AoA"] = x.AoA.round().astype(int)
    x["key"] = geom_key(x)
    x["geom"] = x.key.map(geom_of)
    x = x.dropna(subset=["geom"]).astype({"geom": int}).drop_duplicates(["geom", "AoA"])
    x["Filename"] = "xf_" + x.geom.astype(str)          # one XFOIL polar per geometry
    x["logCD"] = np.log10(x.Cd)
    return x.reset_index(drop=True)


# ----------------------------------------------------------------------------- splits
def split_geoms(d, seed):
    """Deterministic geometry split, 70% train / 15% validation / 15% test.

    The same seed gives every model (and every data source) the same airfoils.
    Returns arrays of geometry ids: (train, validation, test).
    """
    rng = np.random.default_rng(1000 + seed)
    geoms = np.sort(d.geom.unique())
    rng.shuffle(geoms)
    n = len(geoms)
    return geoms[int(.30 * n):], geoms[int(.15 * n): int(.30 * n)], geoms[: int(.15 * n)]


def make_sets(d, seed, train_on="clean", train_frac=1.0):
    """Train / validation / test DataFrames for one seed.

    train_on   "clean": training and validation use clean polars only (the default for every model);
               "all":   noisy polars are kept (used to measure the effect of cleaning).
    train_frac share of the training geometries to keep (learning curves); at least 5 geometries.
    The test set always keeps every polar, so it can be scored on clean and on all polars.
    """
    g_tr, g_va, g_te = split_geoms(d, seed)
    if train_frac < 1.0:
        g_tr = g_tr[: max(5, int(train_frac * len(g_tr)))]
    keep = d.clean if train_on == "clean" else np.ones(len(d), bool)
    tr = d[d.geom.isin(g_tr) & keep]
    va = d[d.geom.isin(g_va) & keep]
    te = d[d.geom.isin(g_te)]
    return tr, va, te


def example_airfoils(te, n=3, seed=3):
    """Fixed, model-independent choice of example test airfoils (same in every notebook)."""
    names = np.sort(te[te.clean].Filename.unique())
    return list(np.random.default_rng(seed).choice(names, n, replace=False))


# ----------------------------------------------------------------------------- label noise
def twin_pairs(d):
    """Every (airfoil, alpha) point that exists in two polars of the same geometry."""
    t2 = d.merge(d, on=["geom", "AoA"])
    return t2[t2.Filename_x < t2.Filename_y]


def polar_stats(d):
    """Per-row robust-fit values used by the data-cleaning experiment.

    Returns (smoothed log10 CD, bad-point flag, per-polar roughness score), each aligned with d.
    """
    fit_cd = pd.Series(index=d.index, dtype=float)
    bad = pd.Series(False, index=d.index)
    score = {}
    for name, g in d.groupby("Filename"):
        g = g.sort_values("AoA")
        a = g.AoA.values.astype(float)
        deg = 3 if len(g) >= 6 else max(1, len(g) - 2)
        rcd, rcl = robust_fit_resid(a, g.logCD.values, deg), robust_fit_resid(a, g.Cl.values, deg)
        fit_cd[g.index] = g.logCD.values - rcd
        bad[g.index] = (np.abs(rcd) > TOL_CD) | (np.abs(rcl) > TOL_CL)
        score[name] = np.sqrt(np.mean(rcd ** 2)) + np.sqrt(np.mean(rcl ** 2))
    return fit_cd, bad, d.Filename.map(score)


def add_cleaning_columns(d, agree_tol=0.02):
    """Copy of d with fitCD, bad, rough and agree (a twin polar matches log10 CD within agree_tol)."""
    c = d.copy()
    c["fitCD"], c["bad"], c["rough"] = polar_stats(c)
    tt = c.reset_index().merge(c[["geom", "AoA", "Filename", "logCD"]], on=["geom", "AoA"], suffixes=("", "_o"))
    tt = tt[tt.Filename != tt.Filename_o]
    c["agree"] = False
    c.loc[tt["index"][(tt.logCD - tt.logCD_o).abs() < agree_tol].unique(), "agree"] = True
    return c
