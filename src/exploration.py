"""Dataset exploration for the report: summary numbers, distributions, PCA of the shape coefficients."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import CST, FEATS
from .data import flag_noise, twin_pairs
from .plotting import BLUE, INK, INK2, NOISY, ORANGE, PAL, SURF, _suptitle
from .xfoil import cst_coords


def summary(d):
    """Key numbers about the dataset (one-row DataFrame per quantity)."""
    pol = d.drop_duplicates("Filename")
    per_geom = d.drop_duplicates("Filename").groupby("geom").size()
    t2 = twin_pairs(d)
    rows = {
        "rows (airfoil, angle points)": len(d),
        "polars (file names)": d.Filename.nunique(),
        "unique geometries (rounded CST)": d.geom.nunique(),
        "geometries listed under two names": int((per_geom > 1).sum()),
        "angles of attack (deg)": f"{d.AoA.min()} to {d.AoA.max()}, {d.AoA.nunique()} values",
        "points per polar (median)": int(d.groupby("Filename").size().median()),
        "clean polars (%)": round(100 * pol.clean.mean(), 1),
        "CL range": f"{d.Cl.min():.3f} to {d.Cl.max():.3f}",
        "CD range": f"{d.Cd.min():.4f} to {d.Cd.max():.4f}",
        "duplicate-airfoil points compared": len(t2),
    }
    return pd.DataFrame({"value": rows})


def noise_sensitivity(d, fracs=(0.15, 0.25, 0.35)):
    """Share of polars flagged noisy for different BAD_FRAC thresholds (0.25 is used)."""
    out = {}
    for bf in fracs:
        f = pd.Series(flag_noise(d, bf), index=d.Filename).groupby(level=0).first()
        out[bf] = round(100 * f.mean(), 1)
    return pd.Series(out, name="% polars flagged noisy").rename_axis("BAD_FRAC")


def distributions(d):
    """Histograms of CL and log10 CD, and the number of points at each angle."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, col, lab in ((axs[0], "Cl", "$C_L$"), (axs[1], "logCD", r"$\log_{10} C_D$")):
        bins = np.linspace(d[col].quantile(0.001), d[col].quantile(0.999), 60)
        ax.hist(d.loc[d.clean, col], bins=bins, color=BLUE, alpha=0.85, label="Clean polars")
        ax.hist(d.loc[~d.clean, col], bins=bins, color=ORANGE, alpha=0.7, label="Noisy polars")
        ax.set_xlabel(lab)
        ax.set_title(f"Distribution of {lab}")
    axs[0].set_ylabel("Points")
    axs[0].legend()
    c = d.groupby(["AoA", "clean"]).size().unstack(fill_value=0)
    axs[2].bar(c.index, c[True], color=BLUE, label="Clean")
    axs[2].bar(c.index, c[False], bottom=c[True], color=ORANGE, label="Noisy")
    axs[2].set_xlabel("α (deg)")
    axs[2].set_title("Points per angle of attack")
    axs[2].grid(axis="x", visible=False)
    _suptitle(fig, "The kanakaero CFD dataset")
    fig.tight_layout()
    return fig


def trends_vs_alpha(d):
    """Median and 10-90% band of CL, CD and the lift-to-drag ratio vs. angle of attack."""
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    dd = d.assign(LD=d.Cl / d.Cd)
    for ax, col, lab in ((axs[0], "Cl", "$C_L$"), (axs[1], "Cd", "$C_D$"), (axs[2], "LD", "$C_L / C_D$")):
        for msk, c, nm in ((dd.clean, BLUE, "Clean polars"), (~dd.clean, ORANGE, "Noisy polars")):
            q = dd[msk].groupby("AoA")[col].quantile([0.1, 0.5, 0.9]).unstack()
            ax.fill_between(q.index, q[0.1], q[0.9], color=c, alpha=0.15, lw=0)
            ax.plot(q.index, q[0.5], "o-", color=c, ms=4, label=nm)
        if col == "Cd":
            ax.set_yscale("log")
        ax.set_xlabel("α (deg)")
        ax.set_title(f"{lab} vs. angle of attack")
    axs[0].set_ylabel("Median (line) and 10–90% band")
    axs[0].legend(loc="upper left")
    _suptitle(fig, "Aerodynamic trends across all airfoils")
    fig.tight_layout()
    return fig


def example_polars(d, n=3, seed=0):
    """Random clean and noisy polars side by side, to show what the noise flag removes."""
    rng = np.random.default_rng(seed)
    pol = d.drop_duplicates("Filename")
    picks = [("Clean", rng.choice(pol[pol.clean].Filename.values, n, replace=False)),
             ("Noisy", rng.choice(pol[~pol.clean].Filename.values, n, replace=False))]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for row, (kind, names) in enumerate(picks):
        for k, name in enumerate(names):
            g = d[d.Filename == name].sort_values("AoA")
            axs[row, 0].plot(g.AoA, g.Cl, "o-", color=PAL[k], ms=4, label=name.strip()[:20])
            axs[row, 1].plot(g.AoA, g.Cd, "o-", color=PAL[k], ms=4)
        axs[row, 0].set_title(f"{kind} polars: $C_L$")
        axs[row, 1].set_title(f"{kind} polars: $C_D$")
        axs[row, 0].legend(fontsize=8)
        for ax in axs[row]:
            ax.set_xlabel("α (deg)")
    fig.tight_layout()
    return fig


def pca_shapes(d):
    """PCA of the 8 CST coefficients (one point per unique geometry).

    Returns (figure, explained-variance table).
    """
    g = d.drop_duplicates("geom")
    Z = StandardScaler().fit_transform(g[CST].values)
    pca = PCA().fit(Z)
    P = pca.transform(Z)
    cl4 = d[(d.AoA == 4) & d.clean].drop_duplicates("geom").set_index("geom").Cl   # CL at 4 deg for colour
    c = g.geom.map(cl4).values
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    ev = pca.explained_variance_ratio_
    axs[0].bar(np.arange(1, 9), 100 * ev, color=BLUE)
    axs[0].plot(np.arange(1, 9), 100 * np.cumsum(ev), "o-", color=INK, ms=4, label="Cumulative")
    axs[0].set_xlabel("Principal component")
    axs[0].set_ylabel("Variance explained (%)")
    axs[0].set_title("PCA of the 8 CST coefficients")
    axs[0].legend()
    axs[0].grid(axis="x", visible=False)
    ok = ~np.isnan(c)
    axs[1].scatter(P[~ok, 0], P[~ok, 1], s=5, color=NOISY, lw=0)
    sc = axs[1].scatter(P[ok, 0], P[ok, 1], s=5, c=c[ok], cmap="viridis", lw=0)
    fig.colorbar(sc, ax=axs[1], label="$C_L$ at α = 4° (clean polars)")
    axs[1].set_xlabel("PC 1")
    axs[1].set_ylabel("PC 2")
    axs[1].set_title("Airfoils in the first two components")
    load = pd.DataFrame(pca.components_[:2].T, index=[f.replace("CST Coeff ", "CST ") for f in CST], columns=["PC 1", "PC 2"])
    x = np.arange(8)
    axs[2].bar(x - 0.2, load["PC 1"], width=0.4, color=BLUE, label="PC 1")
    axs[2].bar(x + 0.2, load["PC 2"], width=0.4, color=ORANGE, label="PC 2")
    axs[2].set_xticks(x)
    axs[2].set_xticklabels(load.index, rotation=45)
    axs[2].axhline(0, color=INK2, lw=1)
    axs[2].set_title("Loadings (CST 1–4 lower, 5–8 upper surface)")
    axs[2].legend()
    axs[2].grid(axis="x", visible=False)
    fig.tight_layout()
    table = pd.DataFrame({"variance_pct": 100 * ev, "cumulative_pct": 100 * np.cumsum(ev)},
                         index=[f"PC{i}" for i in range(1, 9)]).round(2)
    return fig, table


def shape_gallery(d, n=6, seed=0):
    """Airfoil outlines rebuilt from their CST coefficients."""
    g = d.drop_duplicates("geom")
    picks = g.sample(n, random_state=seed)
    fig, axs = plt.subplots(2, n // 2, figsize=(12, 4.2))
    for ax, (_, r) in zip(axs.ravel(), picks.iterrows()):
        x, y = cst_coords(r[CST].values.astype(float))
        ax.fill(x, y, color=BLUE, alpha=0.25)
        ax.plot(x, y, color=BLUE, lw=1.2)
        ax.set_aspect("equal")
        ax.set_title(r.Filename.strip()[:22], fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    _suptitle(fig, "Example airfoils rebuilt from their 8 CST coefficients")
    fig.tight_layout()
    return fig


def correlations(d):
    """Correlation of every input with CL and log10 CD (clean polars)."""
    c = d[d.clean][FEATS + ["Cl", "logCD"]].corr().loc[FEATS, ["Cl", "logCD"]]
    c.index = [f.replace("CST Coeff ", "CST ") for f in FEATS]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["$C_L$", r"$\log_{10} C_D$"])
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels(c.index)
    for i in range(len(c)):
        for j in range(2):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color=SURF if abs(c.values[i, j]) > 0.5 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Input–output correlation (clean polars)")
    fig.tight_layout()
    return fig, c.round(3)
