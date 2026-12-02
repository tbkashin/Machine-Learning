"""Plot style and every figure used in the report. Each function returns the matplotlib figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from .config import CST, FEATS, FIG_DIR, MODELS, SHORT, SLOPE_FLOOR
from .metrics import cd_pct, r2

# colour-blind-checked categorical palette, one fixed colour per model
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
COL = dict(zip(MODELS, PAL))
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, AQUA, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"          # used for clean / noisy and data-source plots
NOISY = "#c9c9c9"


def set_style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "font.size": 10, "legend.frameon": False, "lines.linewidth": 2})


set_style()


def save(fig, name, fig_dir=None, show=True):
    """Save as <fig_dir>/<name>.png at 200 dpi; show it in a notebook, then close it."""
    d = Path(fig_dir) if fig_dir else FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold")


# ============================================================================ model comparison
def accuracy_bars(summ, sd, names=MODELS, n_seeds=5):
    """Fig. 1: headline CL RMSE, log10 CD RMSE and typical CD error for every model."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, met, ttl, fmt in ((axs[0], "CL_RMSE_clean", "Lift: $C_L$ RMSE", "{:.4f}"),
                              (axs[1], "logCD_RMSE_clean", r"Drag: $\log_{10} C_D$ RMSE", "{:.4f}"),
                              (axs[2], "CD_pct_err_clean", "Drag: typical $C_D$ error (%)", "{:.1f}%")):
        m, s = summ.loc[names, met].values, sd.loc[names, met].values
        x = np.arange(len(names))
        ax.bar(x, m, width=0.62, color=[COL[n] for n in names], edgecolor=SURF, linewidth=2)
        ax.errorbar(x, m, yerr=s, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        for xi, v, e in zip(x, m, s):
            ax.text(xi, v + e + 0.015 * m.max(), fmt.format(v), ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[k] for k in names], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl)
        ax.set_ylim(0, (m + s).max() * 1.15)
    axs[0].set_ylabel("Clean test polars (lower is better)")
    _suptitle(fig, f"Accuracy on unseen airfoils — same split, same data, {n_seeds} seeds "
                   "(bar = mean, line = ±1 s.d.)")
    fig.tight_layout()
    return fig


def parity_grid(te, preds, names=MODELS):
    """Fig. 2: predicted vs. true CL (top) and log10 CD (bottom), one column per model."""
    cm = te.clean.values
    fig, axs = plt.subplots(2, len(names), figsize=(3.2 * len(names), 6.6), squeeze=False)
    for j, (col, lab) in enumerate((("Cl", "$C_L$"), ("logCD", r"$\log_{10} C_D$"))):
        t = te[col].values
        lo, hi = np.percentile(t, 0.2), np.percentile(t, 99.8)
        for k, name in enumerate(names):
            ax, p = axs[j, k], preds[name][:, j]
            ax.scatter(t[~cm], p[~cm], s=3, color=NOISY, lw=0, rasterized=True, label="Noisy polars")
            ax.scatter(t[cm], p[cm], s=3, color=COL[name], alpha=0.5, lw=0, rasterized=True, label="Clean polars")
            ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            e = p[cm] - t[cm]
            ax.text(0.04, 0.96, f"R² {r2(t[cm], p[cm]):.3f}\nRMSE {np.sqrt(np.mean(e ** 2)):.3f}",
                    transform=ax.transAxes, va="top", fontsize=8.5, family="monospace")
            if j == 0:
                ax.set_title(name.replace(" (", "\n("), fontsize=10)
            ax.set_xlabel(f"CFD {lab}", fontsize=9)
            if k == 0:
                ax.set_ylabel(f"Predicted {lab}")
    axs[1, 0].legend(loc="lower right", markerscale=4, fontsize=8)
    _suptitle(fig, "Predicted vs. true on the seed-0 test airfoils (scores on clean polars; grey = polars flagged noisy)")
    fig.tight_layout()
    return fig


def parity_rows(te, preds, names):
    """Per-model parity plots, one row per model (used by notebooks 1-3)."""
    cm = te.clean.values
    fig, axs = plt.subplots(len(names), 2, figsize=(10, 4.4 * len(names)), squeeze=False)
    for k, name in enumerate(names):
        for j, (col, lab) in enumerate((("Cl", "$C_L$"), ("logCD", r"$\log_{10} C_D$"))):
            ax, t, p = axs[k, j], te[col].values, preds[name][:, j]
            lo, hi = np.percentile(t, 0.2), np.percentile(t, 99.8)
            ax.scatter(t[~cm], p[~cm], s=4, color=NOISY, lw=0, rasterized=True, label="Noisy polars")
            ax.scatter(t[cm], p[cm], s=4, color=COL[name], alpha=0.5, lw=0, rasterized=True, label="Clean polars")
            ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls="--")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            e = p[cm] - t[cm]
            ax.text(0.04, 0.96, f"R² {r2(t[cm], p[cm]):.3f}\nRMSE {np.sqrt(np.mean(e ** 2)):.3f}",
                    transform=ax.transAxes, va="top", family="monospace")
            ax.set_xlabel(f"CFD {lab}")
            ax.set_ylabel(f"Predicted {lab}")
            ax.set_title(f"{name}: {lab}")
    axs[0, 1].legend(loc="lower right", markerscale=4)
    fig.tight_layout()
    return fig


def error_vs_alpha(te, preds, names=MODELS):
    """Fig. 3: RMSE on clean test polars at each angle of attack."""
    cm = te.clean.values
    tc = te[cm]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, j, col, lab in ((axs[0], 0, "Cl", "$C_L$ RMSE"), (axs[1], 1, "logCD", r"$\log_{10} C_D$ RMSE")):
        for name in names:
            e = (preds[name][cm, j] - tc[col].values) ** 2
            r = pd.Series(e).groupby(tc.AoA.values).mean() ** 0.5
            ax.plot(r.index, r.values, "o-", color=COL[name], ms=4.5, lw=1.8, label=name)
        ax.set_xlabel("Angle of attack α (deg)")
        ax.set_title(f"{lab} by angle of attack")
    axs[0].set_ylabel("RMSE on clean test polars")
    axs[1].legend(loc="upper left", fontsize=8.5)
    _suptitle(fig, "Where each model makes its errors")
    fig.tight_layout()
    return fig


def example_curves(te, fitted, picks, names):
    """Fig. 4: lift curves (top) and drag polars (bottom) for three unseen clean airfoils."""
    al = np.linspace(-4, 8, 241)
    fig, axs = plt.subplots(2, len(picks), figsize=(14, 7.6), squeeze=False)
    for k, fn in enumerate(picks):
        g = te[te.Filename == fn].sort_values("AoA")
        X = np.column_stack([np.tile(g[CST].values[0], (len(al), 1)), al])
        for mn in names:
            p = fitted[mn].predict(X)
            axs[0, k].plot(al, p[:, 0], color=COL[mn], lw=1.8, label=mn)
            axs[1, k].plot(10 ** p[:, 1], p[:, 0], color=COL[mn], lw=1.8)
        axs[0, k].scatter(g.AoA, g.Cl, s=34, color=INK, zorder=5, edgecolor=SURF, linewidth=2, label="CFD data")
        axs[1, k].scatter(g.Cd, g.Cl, s=34, color=INK, zorder=5, edgecolor=SURF, linewidth=2)
        axs[0, k].set_title(fn.strip()[:30], fontsize=10)
        axs[0, k].set_xlabel("α (deg)")
        axs[1, k].set_xlabel("$C_D$")
    axs[0, 0].set_ylabel("$C_L$")
    axs[1, 0].set_ylabel("$C_L$")
    axs[0, 0].legend(loc="upper left", fontsize=8.5)
    _suptitle(fig, "Three unseen clean airfoils: lift curves (top) and drag polars (bottom)")
    fig.tight_layout()
    return fig


def cleaning_effect(res, names=MODELS[:5]):
    """Fig. 5: log10 CD RMSE when trained on all polars vs. clean polars only."""
    both = res[res.model.isin(names)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, met, ttl in ((axs[0], "logCD_RMSE_clean", "scored on clean test polars"),
                         (axs[1], "logCD_RMSE_all", "scored on all test polars")):
        x = np.arange(len(names))
        for i, (src, alpha_, lab) in enumerate((("all", 0.45, "Trained on all polars"),
                                                ("clean", 1.0, "Trained on clean polars only"))):
            gg = both[both.train_on == src].groupby("model")[met]
            m, s = gg.mean().loc[names], gg.std().loc[names]
            xi = x + (i - 0.5) * 0.36
            ax.bar(xi, m, width=0.34, color=[COL[k] for k in names], alpha=alpha_, edgecolor=SURF,
                   linewidth=2, label=lab)
            ax.errorbar(xi, m, yerr=s, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
            for a, v, e in zip(xi, m, s):
                ax.text(a, v + e + 0.002, f"{v:.3f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[k] for k in names], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(r"$\log_{10} C_D$ RMSE, " + ttl)
    axs[0].set_ylabel("RMSE (lower is better)")
    axs[0].legend(loc="upper right", fontsize=8.5)
    _suptitle(fig, "Effect of removing noisy polars from training (pale bar = all polars, solid = clean only)")
    fig.tight_layout()
    return fig


def learning_curves(lc, names=MODELS):
    """Fig. 6: accuracy vs. share of training airfoils."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, met, lab in ((axs[0], "CL_RMSE_clean", "$C_L$ RMSE"), (axs[1], "logCD_RMSE_clean", r"$\log_{10} C_D$ RMSE")):
        for name in names:
            gg = lc[lc.model == name].groupby("frac")[met]
            ax.plot(gg.mean().index * 100, gg.mean().values, "o-", color=COL[name], ms=5, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([3, 10, 30, 100])
        ax.set_xticklabels(["3%", "10%", "30%", "100%"])
        ax.set_xlabel("Share of training airfoils used")
        ax.set_title(f"{lab} vs. amount of training data")
        ax.set_yticks([0.04, 0.06, 0.1, 0.2, 0.4])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_ylabel(f"RMSE on clean test polars (mean of {lc.seed.nunique()} seeds, log scale)")
    axs[0].legend(fontsize=8.5)
    _suptitle(fig, "Learning curves: how much data each model needs")
    fig.tight_layout()
    return fig


def drag_importance(imp_df, names):
    """Fig. 7: permutation importance of each input for the drag prediction."""
    order = imp_df.mean(1).sort_values().index
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(order))
    for i, n in enumerate(names):
        ax.barh(y + (i - (len(names) - 1) / 2) * 0.27, imp_df.loc[order, n], height=0.25, color=COL[n],
                edgecolor=SURF, linewidth=1, label=n)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Increase in $\log_{10} C_D$ RMSE when the input is shuffled")
    ax.set_title("Which inputs drive the drag prediction (permutation importance, clean test polars)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def importance_pair(imp, color_cl=PAL[0], color_cd=PAL[1]):
    """Permutation importance for CL and log10 CD of one model (notebooks 2-3)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, c, col in ((axs[0], "permutation CL", color_cl), (axs[1], "permutation log10 CD", color_cd)):
        s = imp[c].sort_values()
        ax.barh(s.index, s.values, color=col)
        ax.grid(axis="y", visible=False)
        ax.set_title(c.replace("permutation", "Permutation importance:"))
        ax.set_xlabel("RMSE increase when shuffled")
    fig.tight_layout()
    return fig


def ridge_coefficients(coef):
    """Standardised coefficients of the linear Ridge model."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, c, col in ((axs[0], "CL", PAL[0]), (axs[1], "log10 CD", PAL[1])):
        ax.barh(coef.index, coef[c], color=col)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(f"Standardised coefficients: {c}")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ============================================================================ neural network / PINN
def nn_parity(te, pred):
    """Neural network parity plot, clean polars in blue and noisy polars in orange."""
    cm = te.clean.values
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, j, col, lab in ((axs[0], 0, "Cl", "$C_L$"), (axs[1], 1, "logCD", r"$\log_{10} C_D$")):
        t, p = te[col].values, pred[:, j]
        for msk, c, nm in ((~cm, ORANGE, "Noisy polars"), (cm, BLUE, "Clean polars")):
            ax.scatter(t[msk], p[msk], s=4, alpha=0.35, color=c, lw=0, label=nm, rasterized=True)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.text(0.03, 0.97, f"RMSE clean {np.sqrt(np.mean((p[cm] - t[cm]) ** 2)):.3f}\n"
                            f"RMSE all   {np.sqrt(np.mean((p - t) ** 2)):.3f}",
                transform=ax.transAxes, va="top", family="monospace", fontsize=9)
        ax.set_xlabel(f"CFD {lab}")
        ax.set_ylabel(f"Predicted {lab}")
        ax.set_title(lab)
    axs[1].legend(loc="lower right", markerscale=4)
    _suptitle(fig, "Neural network: predicted vs. true on unseen test geometries")
    fig.tight_layout()
    return fig


def nn_examples_by_error(te, pred, model):
    """Lift curves and drag polars for the 25th / 50th / 75th-percentile-error clean test airfoils."""
    cm = te.clean.values
    errs = (te.assign(e=(pred[:, 0] - te.Cl.values) ** 2 + (pred[:, 1] - te.logCD.values) ** 2)[cm]
            .groupby("Filename").e.mean().sort_values())
    picks = [errs.index[int(q * (len(errs) - 1))] for q in (0.25, 0.5, 0.75)]
    al = np.linspace(-4, 8, 121)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.2))
    for k, (name, q) in enumerate(zip(picks, ("25th", "50th", "75th"))):
        g = te[te.Filename == name].sort_values("AoA")
        p = model.predict(np.column_stack([np.tile(g[CST].values[0], (len(al), 1)), al]))
        axs[0, k].plot(al, p[:, 0], color=BLUE, label="Network")
        axs[0, k].scatter(g.AoA, g.Cl, s=36, color=INK, zorder=3, label="CFD", edgecolor=SURF)
        axs[0, k].set_title(f"{name.strip()[:24]}  ({q} pct. error)", fontsize=10.5)
        axs[0, k].set_xlabel("α (deg)")
        axs[1, k].plot(10 ** p[:, 1], p[:, 0], color=BLUE)
        axs[1, k].scatter(g.Cd, g.Cl, s=36, color=INK, zorder=3, edgecolor=SURF)
        axs[1, k].set_xlabel("$C_D$")
    axs[0, 0].set_ylabel("$C_L$")
    axs[1, 0].set_ylabel("$C_L$")
    axs[0, 0].legend(loc="upper left")
    _suptitle(fig, "Neural network: lift curves (top) and drag polars (bottom), three unseen clean airfoils")
    fig.tight_layout()
    return fig


def nn_residuals_vs_alpha(te, pred):
    """Median and 10-90% band of the residuals at each angle, clean vs. noisy polars."""
    cm = te.clean.values
    res = te.assign(rCL=pred[:, 0] - te.Cl.values, rCD=pred[:, 1] - te.logCD.values)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, c, lab in ((axs[0], "rCL", "$C_L$ residual"), (axs[1], "rCD", r"$\log_{10} C_D$ residual")):
        for msk, col, nm, off in ((cm, BLUE, "Clean polars", -0.12), (~cm, ORANGE, "Noisy polars", 0.12)):
            q = res[msk].groupby("AoA")[c].quantile([0.1, 0.5, 0.9]).unstack()
            ax.vlines(q.index + off, q[0.1], q[0.9], color=col, lw=2, alpha=0.6)
            ax.plot(q.index + off, q[0.5], "o", color=col, ms=6, label=nm)
        ax.axhline(0, color=INK2, lw=1, ls="--")
        ax.set_xlabel("α (deg)")
        ax.set_title(lab)
    axs[0].set_ylabel("Predicted − true (median, 10–90%)")
    axs[1].legend(loc="lower left")
    _suptitle(fig, "Neural network: error by angle of attack")
    fig.tight_layout()
    return fig


def physics_ablation_plot(abl, settings, labels):
    """Paired change in RMSE for each lambda > 0 against lambda = 0, per setting."""
    lams = sorted(l for l in abl.lam.unique() if l > 0)
    colors = dict(zip(lams, [AQUA, ORANGE, PAL[4]]))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, met, ttl in ((axs[0], "CL_RMSE_all", "$C_L$ RMSE"), (axs[1], "logCD_RMSE_all", r"$\log_{10} C_D$ RMSE")):
        for i, st in enumerate(settings):
            base = abl[(abl.setting == st) & (abl.lam == 0)].set_index("seed")[met]
            for k, lam in enumerate(lams):
                off = (k - (len(lams) - 1) / 2) * 0.3
                dl = abl[(abl.setting == st) & (abl.lam == lam)].set_index("seed")[met] - base
                ax.scatter(np.full(len(dl), i + off), dl, s=30, color=colors[lam], alpha=0.55, lw=0)
                ax.plot([i + off - 0.1, i + off + 0.1], [dl.mean()] * 2, color=colors[lam], lw=3,
                        label=f"λ = {lam}" if i == 0 else None)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels([labels[s] for s in settings])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Change in {ttl} vs. λ = 0")
        ax.text(0.99, 0.02, "below 0 = physics term helps", transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
    axs[0].set_ylabel("Paired difference (dot = seed, bar = mean)")
    axs[0].legend(loc="upper left")
    _suptitle(fig, "Physics ablation on the CFD data")
    fig.tight_layout()
    return fig


def extrapolation_plot(cfd, ex0, exl, lam):
    """Networks trained on alpha <= 4 deg: three random test airfoils and the median lift slope.

    ex0, exl: (model, test set) for lambda = 0 and lambda = lam.
    """
    al = np.linspace(-4, 8, 121)
    (m0, te0), (ml, _) = ex0, exl
    cand = te0[te0.clean].Filename.unique()
    picks = np.random.default_rng(3).choice(cand, 3, replace=False)
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
    for k, name in enumerate(picks):
        g = cfd[cfd.Filename == name].sort_values("AoA")
        a = axs[k]
        a.axvspan(4, 8.4, color=GRID, alpha=0.6, lw=0)
        X = np.column_stack([np.tile(g[CST].values[0], (len(al), 1)), al])
        for m, col, nm in ((m0, BLUE, "λ = 0"), (ml, ORANGE, f"λ = {lam}")):
            a.plot(al, m.predict(X)[:, 0], color=col, label=nm)
        a.scatter(g.AoA, g.Cl, s=36, color=INK, zorder=3, edgecolor=SURF, label="CFD")
        a.set_title(name.strip()[:24], fontsize=10.5)
        a.set_xlabel("α (deg)")
    axs[0].set_ylabel("$C_L$")
    axs[0].legend(loc="upper left")
    dd = cfd[cfd.clean].sort_values(["Filename", "AoA"]).copy()
    dd["s"] = dd.groupby("Filename").Cl.diff() / dd.groupby("Filename").AoA.diff()
    tm = dd.groupby("AoA").s.median()
    ax = axs[3]
    ax.axvspan(4, 8.4, color=GRID, alpha=0.6, lw=0)
    ax.plot(tm.index - 0.5, tm.values, "o-", color=INK, ms=6, lw=1.5, label="CFD (clean)")
    full = cfd[cfd.geom.isin(te0.geom.unique()) & cfd.clean]
    for m, col, nm in ((m0, BLUE, "λ = 0"), (ml, ORANGE, f"λ = {lam}")):
        s = m.lift_slope(full[FEATS].values)
        med = pd.Series(s).groupby(full.AoA.values).median()
        ax.plot(med.index, med.values, color=col, label=nm)
    ax.axhline(SLOPE_FLOOR, color=INK2, ls="--", lw=1)
    ax.text(8, SLOPE_FLOOR + 0.002, "penalty floor", ha="right", fontsize=8.5, color=INK2)
    ax.axhline(2 * np.pi * np.pi / 180, color=INK2, ls=":", lw=1)
    ax.text(-4, 0.112, "thin-airfoil 2π/rad", fontsize=8.5, color=INK2)
    ax.set_title("Median lift slope")
    ax.set_xlabel("α (deg)")
    ax.set_ylabel("dC$_L$/dα (1/deg)")
    ax.legend(loc="lower left", fontsize=9, bbox_to_anchor=(0, 0.08))
    _suptitle(fig, "Trained on α ≤ 4° (shaded = not seen in training)")
    fig.tight_layout()
    return fig


# ============================================================================ XFOIL vs CFD
def xfoil_summary(xc):
    g = xc.groupby("source").mean(numeric_only=True)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (ttl, col, is_pct) in zip(axs, [("Lift fit (R²)", "CL_R2_all", False), ("Drag fit (R²)", "logCD_R2_all", False),
                                          ("Typical drag error", "logCD_RMSE_all", True)]):
        vals = [g.loc["CFD (CSV)", col], g.loc["XFOIL", col]]
        if is_pct:
            vals = [float(cd_pct(v)) for v in vals]
        ax.bar([0, 1], vals, color=[BLUE, ORANGE], width=0.55, edgecolor=SURF, linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.03, f"±{v:.0f}%" if is_pct else f"{v:.2f}", ha="center",
                    fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Trained on\nCFD (CSV)", "Trained on\nXFOIL"])
        ax.set_ylim(0, max(vals) * 1.18 if is_pct else 1.1)
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl)
    axs[2].set_ylabel("± error in $C_D$ (%)")
    _suptitle(fig, "Same network, same airfoils: CFD labels vs. XFOIL labels")
    fig.tight_layout()
    return fig


def xfoil_parity(fitted):
    fig, axs = plt.subplots(2, 2, figsize=(10, 9.2))
    for row, (src, col) in enumerate((("CFD (CSV)", BLUE), ("XFOIL", ORANGE))):
        info = fitted[src]
        for k, (yc, lab) in enumerate((("Cl", "$C_L$"), ("logCD", r"$\log_{10} C_D$"))):
            ax = axs[row, k]
            t_, p_ = info["te"][yc].values, info["pred"][:, k]
            ax.scatter(t_, p_, s=4, alpha=0.35, color=col, lw=0, rasterized=True)
            lo, hi = (-0.8, 2.0) if k == 0 else (-2.4, -1.0)
            ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.text(0.04, 0.96, f"R² = {r2(t_, p_):.3f}", transform=ax.transAxes, va="top", fontsize=11,
                    fontweight="bold")
            ax.set_title(f"{lab}: trained and tested on {src}")
            ax.set_xlabel(f"True {lab}")
            ax.set_ylabel(f"Predicted {lab}")
    _suptitle(fig, "Predicted vs. true on unseen airfoils")
    fig.tight_layout()
    return fig


def xfoil_examples(cfd, xf, fitted):
    C, X = fitted["CFD (CSV)"], fitted["XFOIL"]
    al = np.linspace(-4, 8, 121)
    common = sorted(set(C["te"].geom) & set(X["te"].geom))
    picks = np.random.default_rng(7).choice(common, 3, replace=False)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.4))
    for k, gid in enumerate(picks):
        gc, gx = cfd[cfd.geom == gid].sort_values("AoA"), xf[xf.geom == gid].sort_values("AoA")
        Xg = np.column_stack([np.tile(gc[CST].values[0], (len(al), 1)), al])
        for info, data, col, nm in ((C, gc, BLUE, "CFD"), (X, gx, ORANGE, "XFOIL")):
            p = info["model"].predict(Xg)
            axs[0, k].plot(al, p[:, 0], color=col, label=f"Model trained on {nm}")
            axs[0, k].scatter(data.AoA, data.Cl, s=30, color=col, edgecolor=INK, lw=0.8, zorder=3, label=f"{nm} data")
            axs[1, k].plot(10 ** p[:, 1], p[:, 0], color=col)
            axs[1, k].scatter(data.Cd, data.Cl, s=30, color=col, edgecolor=INK, lw=0.8, zorder=3)
        axs[0, k].set_title(gc.Filename.iloc[0].strip()[:28], fontsize=10.5)
        axs[0, k].set_xlabel("α (deg)")
        axs[1, k].set_xlabel("$C_D$")
    axs[0, 0].set_ylabel("$C_L$")
    axs[1, 0].set_ylabel("$C_L$")
    axs[0, 0].legend(loc="upper left", fontsize=8.5)
    _suptitle(fig, "Three unseen airfoils (random): lift curves (top), drag polars (bottom)")
    fig.tight_layout()
    return fig


def xfoil_vs_cfd_points(j):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (a, b, lab, lim, lg) in zip(axs, (("Cl_c", "Cl_x", "$C_L$", (-0.8, 2.0), False),
                                              ("Cd_c", "Cd_x", "$C_D$", (0.004, 0.1), True))):
        ax.scatter(j[a], j[b], s=4, alpha=0.3, color=INK2, lw=0, rasterized=True)
        ax.plot(lim, lim, color=ORANGE, lw=1.5, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        if lg:
            ax.set_xscale("log")
            ax.set_yscale("log")
        rr = np.corrcoef(np.log10(j[a]) if lg else j[a], np.log10(j[b]) if lg else j[b])[0, 1]
        ax.text(0.04, 0.96, f"correlation {rr:.2f}", transform=ax.transAxes, va="top", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"CFD {lab}")
        ax.set_ylabel(f"XFOIL {lab}")
        ax.set_title(lab)
    _suptitle(fig, "The two data sources compared: same airfoil, same angle")
    fig.tight_layout()
    return fig
