"""Additional experiments on the neural network:

1. Physics ablation: does the lift-slope penalty help with all data, little data, or extrapolation?
2. Drag-model comparison: shared network vs. a separate drag network, a polynomial head,
   gradient boosting and ensembles.
3. Label noise and data cleaning: duplicate airfoils, and eight training-data cleaning strategies.
4. XFOIL vs. CFD: the same network trained on each data source.
"""
import time

import jax
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import FEATS, SLOPE_FLOOR
from .data import split_geoms
from .metrics import cd_pct, score
from .nn import NeuralNet, f_mlp, f_poly, fit_jax, mlp_init

SETTINGS = ["main", "low_10pct", "low_3pct", "extrap_a<=4"]
SETTING_LABELS = {"main": "All data", "low_10pct": "10% of\ngeometries", "low_3pct": "3% of\ngeometries",
                  "extrap_a<=4": "Extrapolate\nα > 4°"}


# ----------------------------------------------------------------------------- 1. physics ablation
def setting_sets(d, setting, seed):
    """Train / validation / test sets for one ablation setting.

    main          all training geometries
    low_10pct     10% (or 3%) of the training geometries
    extrap_a<=4   train and validate on alpha <= 4 deg, test on alpha > 4 deg
    """
    g_tr, g_va, g_te = split_geoms(d, seed)
    if setting.startswith("low_"):
        pct = int(setting.split("_")[1][:-3])
        g_tr = g_tr[: max(5, int(pct / 100 * len(g_tr)))]
    tr, va, te = d[d.geom.isin(g_tr) & d.clean], d[d.geom.isin(g_va) & d.clean], d[d.geom.isin(g_te)]
    if setting.startswith("extrap"):
        tr, va, te = tr[tr.AoA <= 4], va[va.AoA <= 4], te[te.AoA > 4]
    return tr, va, te


def run_nn(d, setting, seed, lam, epochs=250):
    """Train one network for an ablation setting; returns (result dict, fitted model, test set, predictions)."""
    tr, va, te = setting_sets(d, setting, seed)
    t0 = time.time()
    m = NeuralNet(lam, seed, epochs).fit(tr, va)
    pred = m.predict(te[FEATS].values)
    s = m.lift_slope(te[FEATS].values)
    out = dict(setting=setting, seed=seed, lam=lam, n_train=len(tr), neg_slope_pct=100 * np.mean(s < 0),
               below_floor_pct=100 * np.mean(s < SLOPE_FLOOR), median_slope=np.median(s),
               secs=time.time() - t0, **score(te, pred))
    return out, m, te, pred


def physics_ablation(d, seeds, lams, settings=SETTINGS, epochs=250, log=print):
    """Every setting x seed x lambda. Within a seed, all lambdas share split, initial weights and batch order."""
    rows = []
    for st in settings:
        for sd in seeds:
            for lam in lams:
                r = run_nn(d, st, sd, lam, epochs)[0]
                rows.append(r)
                if log:
                    log(f"{st:12s} seed {sd} lam {lam:<4} CL RMSE {r['CL_RMSE_all']:.4f} | "
                        f"logCD RMSE {r['logCD_RMSE_all']:.4f} ({r['secs']:.0f}s)")
    return pd.DataFrame(rows)


def physics_paired(abl):
    """Paired difference of each lambda > 0 against lambda = 0 (negative = physics term helps)."""
    pr = []
    for (st, lam), gg in abl[abl.lam > 0].groupby(["setting", "lam"]):
        base = abl[(abl.setting == st) & (abl.lam == 0)].set_index("seed")
        gg = gg.set_index("seed")
        for c in ["CL_RMSE_all", "logCD_RMSE_all"]:
            dl = (gg[c] - base.loc[gg.index, c]).values
            pr.append(dict(setting=st, lam=lam, metric=c, diff_mean=dl.mean(), diff_std=dl.std(ddof=1),
                           physics_better=f"{int((dl < 0).sum())}/{len(dl)}",
                           p_value=stats.ttest_1samp(dl, 0).pvalue if len(dl) > 2 else np.nan))
    return pd.DataFrame(pr)


# ----------------------------------------------------------------------------- 2. drag models
def drag_models_seed(d, seed, epochs=250, n_ens=5):
    """log10 CD RMSE of six drag models on one seed's unseen test geometries."""
    g_tr, g_va, g_te = split_geoms(d, seed)
    tr, va, te = d[d.geom.isin(g_tr) & d.clean], d[d.geom.isin(g_va) & d.clean], d[d.geom.isin(g_te)]
    xm, xs, ym, ys = tr[FEATS].values.mean(0), tr[FEATS].values.std(0), tr.logCD.mean(), tr.logCD.std()
    nx = lambda df: ((df[FEATS].values - xm) / xs).astype(np.float32)
    ny = lambda df: ((df.logCD.values - ym) / ys).astype(np.float32)
    P, preds = {}, []
    for s in range(n_ens):                                       # separate drag MLPs (ensemble members)
        p = fit_jax(f_mlp, mlp_init(jax.random.PRNGKey(100 * seed + s), [9, 128, 128, 128, 1]),
                    nx(tr), ny(tr), nx(va), ny(va), 100 * seed + s, epochs)
        preds.append(np.asarray(f_mlp(p, nx(te))) * ys + ym)
    P["drag_mlp"], P["ens_mlp"] = preds[0], np.mean(preds, 0)
    p = fit_jax(f_poly, mlp_init(jax.random.PRNGKey(seed), [8, 128, 128, 128, 4]),
                nx(tr), ny(tr), nx(va), ny(va), seed, epochs)
    P["poly_head"] = np.asarray(f_poly(p, nx(te))) * ys + ym
    gb = HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.05, max_leaf_nodes=63,
                                       l2_regularization=1.0, early_stopping=True, random_state=seed)
    trva = pd.concat([tr, va])
    gb.fit(trva[FEATS].values, trva.logCD.values)
    P["gbm"] = gb.predict(te[FEATS].values)
    P["ens_mlp+gbm"] = 0.5 * (P["ens_mlp"] + P["gbm"])
    P["shared_nn"] = NeuralNet(0.0, seed, epochs).fit(tr, va).predict(te[FEATS].values)[:, 1]
    out = []
    for k, v in P.items():
        for sub, msk in (("clean", te.clean.values), ("all", np.ones(len(te), bool))):
            e = v[msk] - te.logCD.values[msk]
            out.append(dict(seed=seed, model=k, subset=sub, rmse=np.sqrt(np.mean(e ** 2))))
    return out


def drag_model_comparison(d, seeds, epochs=250, n_ens=5, log=print):
    rows = []
    for s in seeds:
        t0 = time.time()
        rows += drag_models_seed(d, s, epochs, n_ens)
        if log:
            log(f"drag models seed {s} done ({time.time() - t0:.0f}s)")
    dm = pd.DataFrame(rows)
    t = dm.pivot_table(index="model", columns="subset", values="rmse", aggfunc="mean")
    t["typical CD error % (clean)"] = cd_pct(t["clean"])
    return dm, t.sort_values("clean")


# ----------------------------------------------------------------------------- 3. label noise
def twin_noise(d):
    """Disagreement between duplicate airfoils: a direct measure of label noise."""
    t2 = d.merge(d, on=["geom", "AoA"])
    t2 = t2[t2.Filename_x < t2.Filename_y]
    rows = []
    for nm, msk in (("all twin pairs", np.ones(len(t2), bool)), ("both polars clean", (t2.clean_x & t2.clean_y).values)):
        dd = (t2.logCD_x - t2.logCD_y)[msk]
        noise = np.sqrt((dd ** 2).mean() / 2)                # per-label noise = pair rms / sqrt(2)
        rows.append(dict(pairs=nm, points=int(msk.sum()), identical_pct=100 * (dd.abs() < 1e-6).mean(),
                         logCD_noise=noise, CD_noise_pct=float(cd_pct(noise)),
                         CL_noise=np.sqrt(((t2.Cl_x - t2.Cl_y)[msk] ** 2).mean() / 2)))
    return pd.DataFrame(rows).set_index("pairs")


def cleaning_variants(tr):
    """Eight ways to build the drag training set: (training rows, label column)."""
    best = tr.loc[tr.groupby("geom").rough.transform("min") == tr.rough]
    best = best[best.Filename == best.groupby("geom").Filename.transform("first")]
    med = tr[tr.clean].groupby(["geom", "AoA"], as_index=False).agg(
        {**{c: "first" for c in FEATS[:8]}, "logCD": "median"})
    return {"A drop noisy polars (current)": (tr[tr.clean], "logCD"), "B no filter": (tr, "logCD"),
            "C drop bad points only": (tr[~tr.bad], "logCD"), "D smooth labels, all polars": (tr, "fitCD"),
            "E drop noisy + smooth": (tr[tr.clean], "fitCD"), "F best twin + drop noisy": (best[best.clean], "logCD"),
            "G best twin + smooth": (best, "fitCD"), "H twin median of clean": (med, "logCD")}


def cleaning_experiment(cl, seeds, epochs=250, log=print):
    """Only the training data changes; test labels are untouched and scored on clean, all and twin-agreement points.

    cl: output of data.add_cleaning_columns(cfd)
    """
    rows = []
    for seed in seeds:
        t0 = time.time()
        g_tr, g_va, g_te = split_geoms(cl, seed)
        te, va = cl[cl.geom.isin(g_te)], cl[cl.geom.isin(g_va) & cl.clean]
        for name, (tr, ycol) in cleaning_variants(cl[cl.geom.isin(g_tr)]).items():
            xm, xs, ym, ys = tr[FEATS].values.mean(0), tr[FEATS].values.std(0), tr[ycol].mean(), tr[ycol].std()
            nx = lambda df: ((df[FEATS].values - xm) / xs).astype(np.float32)
            p = fit_jax(f_mlp, mlp_init(jax.random.PRNGKey(seed), [9, 128, 128, 128, 1]),
                        nx(tr), ((tr[ycol].values - ym) / ys).astype(np.float32),
                        nx(va), ((va.logCD.values - ym) / ys).astype(np.float32), seed, epochs)
            e = np.asarray(f_mlp(p, nx(te))) * ys + ym - te.logCD.values
            r = dict(seed=seed, variant=name, n_train=len(tr))
            for sub, msk in (("clean", te.clean.values), ("all", np.ones(len(te), bool)), ("agree", te.agree.values)):
                r[f"rmse_{sub}"] = np.sqrt(np.mean(e[msk] ** 2))
                r[f"bias_{sub}"] = e[msk].mean()
            rows.append(r)
        if log:
            log(f"cleaning seed {seed} done ({time.time() - t0:.0f}s)")
    cln = pd.DataFrame(rows)
    summary = (cln.groupby("variant")[["n_train", "rmse_agree", "rmse_clean", "rmse_all", "bias_agree"]]
               .mean().sort_values("rmse_agree").round(4))
    return cln, summary


# ----------------------------------------------------------------------------- 4. XFOIL vs CFD
def xfoil_matched_points(cfd, xf):
    """CFD and XFOIL values at the same airfoil and angle (clean CFD polars)."""
    return cfd[cfd.clean].drop_duplicates(["geom", "AoA"]).merge(
        xf[["geom", "AoA", "Cl", "Cd", "logCD"]], on=["geom", "AoA"], suffixes=("_c", "_x"))


def xfoil_comparison(cfd, xf, xf_flag, seeds, epochs=250, log=print):
    """Same network (lambda = 0) and same geometry splits, trained and tested on each data source."""
    sources = (("CFD (CSV)", cfd), ("XFOIL", xf.assign(clean=True)), ("XFOIL filtered", xf.assign(clean=~xf_flag)))
    rows, fitted = [], {}
    for s in seeds:
        for name, d in sources:
            r, m, te, pred = run_nn(d, "main", s, 0.0, epochs)
            r["source"] = name
            rows.append(r)
            if s == seeds[0]:
                fitted[name] = dict(model=m, te=te, pred=pred)
            if log:
                log(f"seed {s} {name:15s} CL R2 {r['CL_R2_all']:.4f} | logCD R2 {r['logCD_R2_all']:.4f}")
    xc = pd.DataFrame(rows)
    cols = ["CL_R2_all", "CL_RMSE_all", "logCD_R2_all", "logCD_RMSE_all", "logCD_R2_clean", "logCD_RMSE_clean"]
    summ = xc.groupby("source")[cols].mean()
    summ["typical CD error %"] = cd_pct(summ.logCD_RMSE_all)
    return xc, summ, fitted
