"""One place to build any of the six compared models by name, and to save / load them."""
from pathlib import Path

import joblib

from .classical import make_classical
from .config import MODELS, SLUG
from .nn import NeuralNet


def build(name, seed=0, epochs=250):
    """Fresh, untrained model. Every model has .fit(train_df, val_df) and .predict(X)."""
    if name == "Neural network":
        return NeuralNet(0.0, seed, epochs)
    if name.startswith("PINN"):
        return NeuralNet(0.5, seed, epochs)
    return make_classical(name, seed)


def save_model(model, name, model_dir, seed=0):
    """Save a fitted model to model_dir/<slug>_seed<seed>.pkl (NN: weights + scaling; sklearn: joblib)."""
    path = Path(model_dir) / f"{SLUG[name]}_seed{seed}.pkl"
    if isinstance(model, NeuralNet):
        model.save(path)
    else:
        joblib.dump(model, path, compress=("xz", 9))   # xz keeps every file under 25 MB (GitHub web upload limit)
    return path


def load_model(name, model_dir, seed=0):
    path = Path(model_dir) / f"{SLUG[name]}_seed{seed}.pkl"
    if name == "Neural network" or name.startswith("PINN"):
        return NeuralNet.load(path)
    return joblib.load(path)


__all__ = ["MODELS", "build", "save_model", "load_model"]
