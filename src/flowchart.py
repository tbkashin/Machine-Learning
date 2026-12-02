"""Draws the method flowchart used in the report: python -m src.flowchart"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .config import FIG_DIR  # noqa: E402

INK, INK2 = "#191919", "#555555"
FILL = {"data": "#e3eefb", "prep": "#fff1df", "model": "#e2f5ee", "eval": "#f6e6f0", "out": "#eeeeee"}
EDGE = {"data": "#257de0", "prep": "#f47230", "model": "#00a37a", "eval": "#c75a92", "out": "#888888"}


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6))
    ax.text(x, y + h / 2 - 0.022, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(x, y + h / 2 - 0.058, body, ha="center", va="top", fontsize=8.4, color=INK2, linespacing=1.35)


def arrow(ax, p, q, text=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=INK2,
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + 0.008, (p[1] + q[1]) / 2, text, fontsize=8, color=INK2, va="center")


def draw():
    fig = plt.figure(figsize=(12, 9.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.30, 0.925, 0.42, 0.11, "1. Data",
        "kanakaero CFD dataset: 33,705 points, 2,946 polars\n8 CST shape coefficients + α (−4° to 8°) → $C_L$, $C_D$",
        "data")
    box(ax, 0.75, 0.925, 0.36, 0.11, "Optional: XFOIL data",
        "same airfoils rebuilt from CST\nXFOIL, Re = 10⁵, Ncrit = 9", "data")

    box(ax, 0.30, 0.755, 0.42, 0.14, "2. Preprocessing",
        "target transform: $\\log_{10} C_D$\ngeometry id from rounded CST (1,013 duplicate shapes)\n"
        "noise flag: robust cubic fit per polar → 45% flagged\ninputs and targets standardised (NN)", "prep")

    box(ax, 0.30, 0.585, 0.42, 0.11, "3. Split by geometry (5 seeds)",
        "70% train / 15% validation / 15% test airfoils\ntrain + validation: clean polars only; test: all polars",
        "prep")

    xs = [0.1, 0.3, 0.5, 0.7, 0.9]
    titles = ["Ridge", "Random forest", "Gradient boosting", "Neural network", "PINN"]
    bodies = ["linear and\ncubic features", "separate lift and\ndrag forests", "separate lift and\ndrag models",
              "3×128 swish trunk;\ndrag head gets $C_L$", "NN + λ · slope penalty\n$dC_L/dα$ by autodiff"]
    for x, t, b in zip(xs, titles, bodies):
        box(ax, x, 0.405, 0.165, 0.12, t, b, "model")
    ax.text(0.33, 0.507, "4. Models (same inputs, same split, same metrics)", ha="left", fontsize=10.5,
            fontweight="bold", color=INK)

    box(ax, 0.30, 0.215, 0.56, 0.13, "5. Evaluation on unseen airfoils",
        "R², RMSE, MAE for $C_L$ and $\\log_{10} C_D$, on clean and on all test polars\n"
        "mean ± s.d. over 5 seeds; paired t-tests vs. the NN\nlift slope and curve smoothness; permutation importance",
        "eval")
    box(ax, 0.79, 0.215, 0.34, 0.13, "6. Follow-up experiments (NN / PINN)",
        "physics ablation (λ, little data, α > 4°)\nlearning curves; training on all vs. clean\n"
        "drag models; data cleaning; XFOIL vs. CFD", "eval")

    box(ax, 0.5, 0.06, 0.6, 0.075, "7. Outputs", "results/*.csv tables, results/figures, saved models in results/models",
        "out")

    line = dict(color=INK2, lw=1.4)
    arrow(ax, (0.30, 0.87), (0.30, 0.825))
    arrow(ax, (0.30, 0.685), (0.30, 0.64))
    ax.plot([0.30, 0.30], [0.53, 0.495], **line)              # split -> bus -> every model
    ax.plot([xs[0], xs[-1]], [0.495, 0.495], **line)
    for x in xs:
        arrow(ax, (x, 0.495), (x, 0.465))
    ax.plot([xs[0], xs[-1]], [0.315, 0.315], **line)          # every model -> bus -> evaluation
    for x in xs:
        ax.plot([x, x], [0.345, 0.315], **line)
    arrow(ax, (0.30, 0.315), (0.30, 0.28))
    arrow(ax, (0.79, 0.315), (0.79, 0.28))
    ax.plot([0.985, 0.985], [0.925, 0.215], **line)             # XFOIL -> follow-up experiments
    ax.plot([0.93, 0.985], [0.925, 0.925], **line)
    arrow(ax, (0.985, 0.215), (0.962, 0.215))
    ax.text(0.977, 0.62, "same network,\nXFOIL labels", fontsize=8, color=INK2, ha="right")
    arrow(ax, (0.30, 0.15), (0.45, 0.098))
    arrow(ax, (0.79, 0.15), (0.6, 0.098))
    return fig


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = draw()
    fig.savefig(FIG_DIR / "method_flowchart.png", dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", FIG_DIR / "method_flowchart.png")
