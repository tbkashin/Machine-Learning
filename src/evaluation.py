"""Training loops over seeds, summary tables, paired tests and physics-consistency checks."""
import time

import numpy as np
import pandas as pd
from scipy import stats

from .config import CST, FEATS
from .data import make_sets
from .metrics import score
from .models import build

SUMMARY_COLS = ["CL_R2_clean", "CL_RMSE_clean", "CL_MAE_clean", "logCD_R2_clean", "logCD_RMSE_clean",
                "logCD_MAE_clean", "CD_pct_err_clean", "CL_R2_all", "CL_RMSE_all", "logCD_R2_all",
                "logCD_RMSE_all", "CD_pct_err_all"]


# ----------------------------------------------------------------------------- physics checks
def lift_slope_fd(m, X, h=0.5):
    """Central finite-difference dCL/dalpha (per degree); works for any model."""
    Xp, Xm = X.copy(), X.copy()
    Xp[:, 8] += h
    Xm[:, 8] -= h
    return (m.predict(Xp)[:, 0] - m.predict(Xm)[:, 0]) / (2 * h)


def _curve_grid(te, step=0.1):
    """Every test geometry evaluated on a fine alpha grid from -4 to 8 deg."""
    al = np.round(np.arange(-4, 8.001, step), 2)
    g = te.drop_duplicates("geom")
    X = np.column_stack([np.repeat(g[CST].values, len(al), 0), np.tile(al, len(g))])
    return al, g, X


def smoothness(m, te):
    """Share of the predicted lift curve that is flat (tree steps) or has negative slope."""
    al, g, X = _curve_grid(te)
    cl = m.predict(X)[:, 0].reshape(len(g), len(al))
    dcl = np.diff(cl, axis=1) / 0.1
    return dict(flat_pct=100 * np.mean(np.abs(dcl) < 1e-6), neg_slope_grid_pct=100 * np.mean(dcl < 0))


def physics_consistency(fitted, te):
    """Median lift slope, % negative slope below 6 deg, and % flat steps, for each fitted model."""
    rows = []
    for n, m in fitted.items():
        a2, g0, X = _curve_grid(te)
        cl = m.predict(X)[:, 0].reshape(len(g0), len(a2))
        dcl = np.diff(cl, axis=1) / 0.1
        low = a2[:-1] <= 6
        rows.append(dict(model=n, median_lift_slope_per_deg=np.median(dcl[:, low]),
                         pct_negative_slope_below_6deg=100 * np.mean(dcl[:, low] < 0),
                         pct_flat_steps=100 * np.mean(np.abs(dcl) < 1e-6)))
    return pd.DataFrame(rows).set_index("model").round(4)


# ----------------------------------------------------------------------------- training loops
def evaluate(d, names, seeds, epochs=250, train_on="clean", physics=True, keep_seed=0, log=print):
    """Train and score every model on every seed (same split for all models).

    Returns (DataFrame with one row per model and seed, {name: fitted model} for keep_seed).
    physics=True also records lift-slope statistics and curve smoothness.
    """
    rows, keep, t0 = [], {}, time.time()
    for seed in seeds:
        tr, va, te = make_sets(d, seed, train_on=train_on)
        for name in names:
            t = time.time()
            m = build(name, seed, epochs).fit(tr, va)
            fit_s = time.time() - t
            X = te[FEATS].values
            pred = m.predict(X)
            r = dict(model=name, seed=seed, train_on=train_on, n_train=len(tr), fit_seconds=fit_s)
            if physics:
                s = lift_slope_fd(m, X)
                r.update(median_lift_slope=np.median(s), neg_lift_slope_pct=100 * np.mean(s < 0))
            r.update(score(te, pred))
            if seed == keep_seed:
                if physics:
                    r.update(smoothness(m, te))
                keep[name] = m
            rows.append(r)
            if log:
                log(f"[{train_on}] seed {seed} {name:24s} CL R2 {r['CL_R2_clean']:.4f}/{r['CL_R2_all']:.4f}  "
                    f"logCD RMSE {r['logCD_RMSE_clean']:.4f}/{r['logCD_RMSE_all']:.4f}  "
                    f"({fit_s:.0f}s, total {time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), keep


def learning_curve(d, names, seeds, fracs=(0.03, 0.1, 0.3, 1.0), epochs=250, log=print):
    """Accuracy vs. share of training geometries (validation and test sets unchanged)."""
    lc = []
    for seed in seeds:
        for frac in fracs:
            tr, va, te = make_sets(d, seed, train_frac=frac)
            for name in names:
                m = build(name, seed, epochs).fit(tr, va)
                lc.append(dict(model=name, seed=seed, frac=frac, n_train=len(tr),
                               **score(te, m.predict(te[FEATS].values))))
                if log:
                    log(f"LC seed {seed} frac {frac} {name:24s} logCD {lc[-1]['logCD_RMSE_clean']:.4f}")
    return pd.DataFrame(lc)


# ----------------------------------------------------------------------------- tables & tests
def summarize(res, names, cols=SUMMARY_COLS):
    """Mean, s.d. and a 'mean ± s.d.' string table over seeds, one row per model."""
    cols = [c for c in cols if c in res.columns]
    g = res.groupby("model")[cols]
    mean, sd = g.mean().loc[names], g.std().loc[names]
    table = mean.round(4).astype(str) + " ± " + sd.round(4).astype(str)
    return mean, sd, table


def paired_vs(res, names, ref="Neural network",
              metrics=("CL_RMSE_clean", "logCD_RMSE_clean", "CL_RMSE_all", "logCD_RMSE_all")):
    """Paired comparison with a reference model: same seeds = same airfoils, one-sample t-test on the differences."""
    out = []
    for met in metrics:
        pv = res.pivot(index="seed", columns="model", values=met)
        for other in names:
            if other == ref:
                continue
            dl = pv[ref] - pv[other]
            out.append(dict(metric=met, compared_with=other, NN_minus_other=dl.mean(), sd=dl.std(),
                            NN_better_seeds=f"{int((dl < 0).sum())}/{len(dl)}",
                            p_value=stats.ttest_1samp(dl, 0).pvalue))
    return pd.DataFrame(out).round(4)


def permutation_importance(model, X, y, target, rng, n_rep=5):
    """Increase in RMSE of output `target` (0 = CL, 1 = log10 CD) when each input is shuffled."""
    base = np.sqrt(np.mean((model.predict(X)[:, target] - y) ** 2))
    v = []
    for f in range(X.shape[1]):
        r = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, f] = rng.permutation(Xp[:, f])
            r.append(np.sqrt(np.mean((model.predict(Xp)[:, target] - y) ** 2)) - base)
        v.append(np.mean(r))
    return np.array(v)


def feature_labels():
    return [f.replace("CST Coeff ", "CST ") for f in FEATS]
