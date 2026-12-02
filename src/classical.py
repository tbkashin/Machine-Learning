"""Comparison models: Ridge regression, random forest and gradient boosting (scikit-learn).

Every model takes the same 9 inputs (8 CST coefficients + alpha) and predicts [CL, log10 CD].
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .config import FEATS, TARGETS


class Decoupled:
    """One model for CL and a separate one for log10 CD (random forest, gradient boosting)."""

    def __init__(self, lift, drag):
        self.lift, self.drag = lift, drag

    def fit(self, tr, va=None):           # va is unused; kept so every model has the same interface
        X = tr[FEATS].values
        self.lift.fit(X, tr.Cl.values)
        self.drag.fit(X, tr.logCD.values)
        return self

    def predict(self, X):
        return np.column_stack([self.lift.predict(X), self.drag.predict(X)])


class Joint:
    """One multi-output model for both targets (Ridge)."""

    def __init__(self, m):
        self.m = m

    def fit(self, tr, va=None):
        self.m.fit(tr[FEATS].values, tr[TARGETS].values)
        return self

    def predict(self, X):
        return self.m.predict(X)


def make_classical(name, seed=0, n_jobs=-1):
    """Build one of the four scikit-learn models with the hand-set hyperparameters."""
    if name == "Ridge (linear)":
        return Joint(make_pipeline(StandardScaler(), Ridge(alpha=1.0)))
    if name == "Ridge (cubic features)":
        # cubic polynomial features include geometry x alpha cross terms
        return Joint(make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), Ridge(alpha=1.0)))
    if name == "Random Forest":
        return Decoupled(RandomForestRegressor(n_estimators=100, max_depth=12, random_state=seed, n_jobs=n_jobs),
                         RandomForestRegressor(n_estimators=150, max_depth=15, random_state=seed, n_jobs=n_jobs))
    if name == "Gradient Boosting":
        return Decoupled(HistGradientBoostingRegressor(max_iter=150, max_depth=10, learning_rate=0.1,
                                                       random_state=seed),
                         HistGradientBoostingRegressor(max_iter=300, max_depth=15, learning_rate=0.05,
                                                       l2_regularization=0.1, random_state=seed))
    raise ValueError(name)


def gbt_grid_search(tr, seed=0):
    """Optional grouped grid search for the drag model (GroupKFold on geometry, so twins can't leak)."""
    from sklearn.model_selection import GridSearchCV, GroupKFold
    grid = {"learning_rate": [0.03, 0.05, 0.1], "max_iter": [200, 300, 500], "max_depth": [6, 10, 15],
            "l2_regularization": [0.1, 1.0, 5.0]}
    gs = GridSearchCV(HistGradientBoostingRegressor(random_state=seed), grid,
                      scoring="neg_root_mean_squared_error", cv=GroupKFold(3), n_jobs=-1, verbose=1)
    gs.fit(tr[FEATS].values, tr.logCD.values, groups=tr.geom.values)
    return gs
