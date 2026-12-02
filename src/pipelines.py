"""End-to-end pipelines. Each one trains, scores, writes its tables to results/ and its figures to
results/figures/. The notebooks and the command line (src/run.py) both call these functions.
"""
import time

import numpy as np
import pandas as pd

from . import exploration as ex
from . import plotting as pl
from .config import FEATS, MODELS, ensure_dirs, mode as get_mode
from .data import add_cleaning_columns, example_airfoils, load_xfoil, make_sets, flag_noise
from .evaluation import (evaluate, feature_labels, learning_curve, paired_vs, permutation_importance,
                         physics_consistency, summarize)
from .experiments import (SETTING_LABELS, SETTINGS, cleaning_experiment, drag_model_comparison,
                          physics_ablation, physics_paired, run_nn, twin_noise, xfoil_comparison,
                          xfoil_matched_points)
from .config import XFOIL_CSV
from .models import save_model


def _out(out_dir):
    r, f, m = ensure_dirs(out_dir)
    return r, f, m


# ============================================================================ 0. data exploration
def explore(d, out_dir=None, show=True):
    """Dataset summary, noise-flag sensitivity, distributions, trends, PCA and correlations."""
    r, f, _ = _out(out_dir)
    s = ex.summary(d)
    s.to_csv(r / "data_summary.csv")
    ns = ex.noise_sensitivity(d)
    ns.to_csv(r / "data_noise_sensitivity.csv")
    pl.save(ex.distributions(d), "data_fig1_distributions", f, show)
    pl.save(ex.trends_vs_alpha(d), "data_fig2_trends_vs_alpha", f, show)
    pl.save(ex.example_polars(d), "data_fig3_clean_vs_noisy_polars", f, show)
    fig, pca_tab = ex.pca_shapes(d)
    pl.save(fig, "data_fig4_pca_cst", f, show)
    pca_tab.to_csv(r / "data_pca_explained_variance.csv")
    pl.save(ex.shape_gallery(d), "data_fig5_airfoil_shapes", f, show)
    fig, corr = ex.correlations(d)
    pl.save(fig, "data_fig6_correlations", f, show)
    corr.to_csv(r / "data_correlations.csv")
    tn = twin_noise(d)
    tn.to_csv(r / "data_twin_label_noise.csv")
    return dict(summary=s, noise_sensitivity=ns, pca=pca_tab, correlations=corr, twin_noise=tn)


# ============================================================================ 1-3. one model family
def single_family(d, names, tag, run_mode="full", out_dir=None, show=True, save_models=False):
    """Notebooks 1-3: one model family over all seeds, its figures and (for trees) feature importance."""
    cfg = get_mode(run_mode)
    r, f, mdir = _out(out_dir)
    res, fit0 = evaluate(d, names, cfg["seeds"], cfg["epochs"], physics=False)
    mean, sd, table = summarize(res, names)
    res.to_csv(r / f"{tag}_per_seed.csv", index=False)
    table.T.to_csv(r / f"{tag}_summary.csv")
    if save_models:
        for n, m in fit0.items():
            save_model(m, n, mdir, seed=0)

    tr, va, te = make_sets(d, 0)
    preds = {n: fit0[n].predict(te[FEATS].values) for n in names}
    pl.save(pl.parity_rows(te, preds, names), f"{tag}_parity", f, show)
    pl.save(pl.error_vs_alpha(te, preds, names), f"{tag}_error_vs_alpha", f, show)
    pl.save(pl.example_curves(te, fit0, example_airfoils(te), names), f"{tag}_example_airfoils", f, show)

    extra = {}
    if tag == "ridge":
        lin = fit0["Ridge (linear)"].m[-1]
        coef = pd.DataFrame(lin.coef_.T, index=feature_labels(), columns=["CL", "log10 CD"])
        coef.round(4).to_csv(r / "ridge_coefficients.csv")
        pl.save(pl.ridge_coefficients(coef), "ridge_coefficients", f, show)
        extra["coefficients"] = coef
    else:
        m = fit0[names[0]]
        tc = te[te.clean]
        X, rng, perm = tc[FEATS].values, np.random.default_rng(0), {}
        for j, (tgt, col) in enumerate((("CL", "Cl"), ("log10 CD", "logCD"))):
            perm[tgt] = permutation_importance(m, X, tc[col].values, j, rng)
        imp = pd.DataFrame({"impurity CL": getattr(m.lift, "feature_importances_", np.nan),
                            "impurity log10 CD": getattr(m.drag, "feature_importances_", np.nan),
                            "permutation CL": perm["CL"], "permutation log10 CD": perm["log10 CD"]},
                           index=feature_labels())
        imp.round(4).to_csv(r / f"{tag}_feature_importance.csv")
        pl.save(pl.importance_pair(imp), f"{tag}_feature_importance", f, show)
        extra["importance"] = imp
    return dict(per_seed=res, table=table.T, fitted=fit0, **extra)


# ============================================================================ 4. neural network / PINN
def neural_network(d, run_mode="full", out_dir=None, show=True, ablation=True):
    """Main NN result on seed 0, its figures, then the physics ablation and the extrapolation test."""
    cfg = get_mode(run_mode)
    r, f, _ = _out(out_dir)
    out = {}
    res0, m0, te, pred = run_nn(d, "main", cfg["seeds"][0], 0.0, cfg["epochs"])
    out["seed0"] = pd.Series(res0)
    pl.save(pl.nn_parity(te, pred), "nn_fig1_parity", f, show)
    pl.save(pl.nn_examples_by_error(te, pred, m0), "nn_fig2_example_airfoils", f, show)
    pl.save(pl.nn_residuals_vs_alpha(te, pred), "nn_fig3_residuals_vs_alpha", f, show)
    if ablation:
        t0 = time.time()
        abl = physics_ablation(d, cfg["seeds"], cfg["lams"], SETTINGS, cfg["epochs"])
        abl.to_csv(r / "physics_ablation.csv", index=False)
        cols = ["CL_RMSE_all", "CL_RMSE_clean", "logCD_RMSE_all", "logCD_RMSE_clean", "CL_R2_all", "median_slope"]
        g = abl.groupby(["setting", "lam"])[cols]
        out["ablation_table"] = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
        out["ablation_table"].to_csv(r / "physics_ablation_summary.csv")
        out["paired"] = physics_paired(abl).round(4)
        out["paired"].to_csv(r / "physics_paired.csv", index=False)
        pl.save(pl.physics_ablation_plot(abl, SETTINGS, SETTING_LABELS), "nn_fig4_physics_ablation", f, show)
        lam = max(cfg["lams"])
        _, e0, te0, _ = run_nn(d, "extrap_a<=4", cfg["seeds"][0], 0.0, cfg["epochs"])
        _, el, _, _ = run_nn(d, "extrap_a<=4", cfg["seeds"][0], lam, cfg["epochs"])
        pl.save(pl.extrapolation_plot(d, (e0, te0), (el, te0), lam), "nn_fig5_extrapolation", f, show)
        out["ablation"] = abl
        print(f"ablation: {time.time() - t0:.0f}s")
    return out


# ============================================================================ 5. full comparison
def comparison(d, run_mode="full", out_dir=None, show=True, save_models=True, learning=None):
    """Every model on every seed, trained on clean and on all polars, the learning curve,
    all summary tables and figures 1-7 (notebook 5)."""
    cfg = get_mode(run_mode)
    learning = cfg["learning_curve"] if learning is None else learning
    r, f, mdir = _out(out_dir)
    seeds, ep = cfg["seeds"], cfg["epochs"]

    main, fitted = evaluate(d, MODELS, seeds, ep, train_on="clean")
    allp, _ = evaluate(d, MODELS[:5], seeds, ep, train_on="all", physics=False)
    res = pd.concat([main, allp], ignore_index=True)
    res.to_csv(r / "results_main.csv", index=False)
    if save_models:
        for n, m in fitted.items():
            save_model(m, n, mdir, seed=seeds[0])

    if learning:
        lc = learning_curve(d, MODELS, seeds[:3], epochs=ep)
        lc.to_csv(r / "results_learning_curve.csv", index=False)

    cols = ["CL_R2_clean", "CL_RMSE_clean", "CL_MAE_clean", "logCD_R2_clean", "logCD_RMSE_clean", "logCD_MAE_clean",
            "CD_pct_err_clean", "CL_R2_all", "CL_RMSE_all", "logCD_R2_all", "logCD_RMSE_all", "CD_pct_err_all",
            "neg_lift_slope_pct"]
    summ, sd, tbl = summarize(main, MODELS, cols)
    summ.round(4).to_csv(r / "results_summary_mean.csv")
    sd.round(4).to_csv(r / "results_summary_std.csv")
    tbl.to_csv(r / "results_summary_table.csv")
    paired = paired_vs(main, MODELS)
    paired.to_csv(r / "results_paired_vs_NN.csv", index=False)

    figures(d, res, fitted, seeds, out_dir, show, lc_path=(r / "results_learning_curve.csv") if learning else None)
    return dict(results=res, summary=tbl.T, paired=paired, fitted=fitted)


def figures(d, res, fitted, seeds, out_dir=None, show=True, lc_path=None):
    """Figures 1-7 and the physics-consistency table from the comparison results.

    fitted: {name: model fitted on seed 0}, as returned by evaluate() or loaded from results/models.
    """
    r, f, _ = _out(out_dir)
    main = res[res.train_on == "clean"]
    summ, sd, _ = summarize(main, MODELS, ["CL_RMSE_clean", "logCD_RMSE_clean", "CD_pct_err_clean"])
    pl.save(pl.accuracy_bars(summ, sd, MODELS, main.seed.nunique()), "fig1_accuracy_comparison", f, show)

    tr, va, te = make_sets(d, 0)
    preds = {n: fitted[n].predict(te[FEATS].values) for n in MODELS}
    pl.save(pl.parity_grid(te, preds, MODELS), "fig2_parity_all_models", f, show)
    pl.save(pl.error_vs_alpha(te, preds, MODELS), "fig3_error_vs_alpha", f, show)
    show4 = ["Ridge (cubic features)", "Random Forest", "Gradient Boosting", "Neural network"]
    pl.save(pl.example_curves(te, fitted, example_airfoils(te), show4), "fig4_example_airfoils", f, show)
    if (res.train_on == "all").any():
        pl.save(pl.cleaning_effect(res, MODELS[:5]), "fig5_cleaning_effect", f, show)
    if lc_path is not None and lc_path.exists():
        pl.save(pl.learning_curves(pd.read_csv(lc_path), MODELS), "fig6_learning_curve", f, show)

    names = ["Random Forest", "Gradient Boosting", "Neural network"]
    tc = te[te.clean]
    Xc, yc = tc[FEATS].values, tc.logCD.values
    rng = np.random.default_rng(0)
    imp = pd.DataFrame({n: permutation_importance(fitted[n], Xc, yc, 1, rng) for n in names}, index=feature_labels())
    imp.to_csv(r / "results_drag_importance.csv")
    pl.save(pl.drag_importance(imp, names), "fig7_drag_feature_importance", f, show)

    phys = physics_consistency({n: fitted[n] for n in MODELS}, te)
    phys.to_csv(r / "results_physics_consistency.csv")
    return phys


# ============================================================================ 6. extra experiments
def extras(d, run_mode="full", out_dir=None, show=True, xfoil_csv=XFOIL_CSV):
    """Drag-model comparison, label noise and data cleaning, and XFOIL vs. CFD (if the XFOIL CSV exists)."""
    cfg = get_mode(run_mode)
    r, f, _ = _out(out_dir)
    out = {}
    dm, dm_tab = drag_model_comparison(d, cfg["seeds"], cfg["epochs"], cfg["n_ens"])
    dm.to_csv(r / "drag_models.csv", index=False)
    dm_tab.round(4).to_csv(r / "drag_models_summary.csv")
    out["drag_models"] = dm_tab

    out["twin_noise"] = twin_noise(d)
    cl = add_cleaning_columns(d)
    cln, cln_tab = cleaning_experiment(cl, cfg["seeds"], cfg["epochs"])
    cln.to_csv(r / "cleaning.csv", index=False)
    cln_tab.to_csv(r / "cleaning_summary.csv")
    out["cleaning"] = cln_tab

    if xfoil_csv is not None and xfoil_csv.exists():
        xf = load_xfoil(d, xfoil_csv)
        xf_flag = flag_noise(xf)
        j = xfoil_matched_points(d, xf)
        xc, xsum, fitted = xfoil_comparison(d, xf, xf_flag, cfg["seeds"], cfg["epochs"])
        xc.to_csv(r / "xfoil_vs_cfd.csv", index=False)
        xsum.round(4).to_csv(r / "xfoil_vs_cfd_summary.csv")
        pl.save(pl.xfoil_summary(xc), "xfoil_fig1_summary", f, show)
        pl.save(pl.xfoil_parity(fitted), "xfoil_fig2_parity", f, show)
        pl.save(pl.xfoil_examples(d, xf, fitted), "xfoil_fig3_example_airfoils", f, show)
        pl.save(pl.xfoil_vs_cfd_points(j), "xfoil_fig4_xfoil_vs_cfd_data", f, show)
        out["xfoil"] = xsum
    else:
        print(f"{xfoil_csv} not found: XFOIL comparison skipped (see src/xfoil.py to generate it)")
    return out
