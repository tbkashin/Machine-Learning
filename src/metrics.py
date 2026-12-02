"""The metrics used for every model, so results are directly comparable."""
import numpy as np

from .config import TARGETS


def r2(y, f):
    """Coefficient of determination."""
    return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def cd_pct(log_rmse):
    """Typical CD error in percent, from an RMSE in log10 CD."""
    return 100 * (10 ** np.asarray(log_rmse) - 1)


def score(te, pred):
    """R², RMSE and MAE for CL and log10 CD, on all test polars and on clean test polars.

    te:   test DataFrame (needs Cl, logCD and clean columns)
    pred: (n, 2) array of predicted [CL, log10 CD] for the rows of te
    """
    true = te[TARGETS].values
    out = {}
    for sub, m in (("all", np.ones(len(te), bool)), ("clean", te.clean.values)):
        for j, nm in enumerate(["CL", "logCD"]):
            e = pred[m, j] - true[m, j]
            out[f"{nm}_RMSE_{sub}"] = np.sqrt(np.mean(e ** 2))
            out[f"{nm}_MAE_{sub}"] = np.mean(np.abs(e))
            out[f"{nm}_R2_{sub}"] = 1 - np.sum(e ** 2) / np.sum((true[m, j] - true[m, j].mean()) ** 2)
        out[f"CD_pct_err_{sub}"] = float(cd_pct(out[f"logCD_RMSE_{sub}"]))
    return out
