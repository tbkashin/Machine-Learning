"""Neural network and physics-informed neural network (PINN) in JAX.

Architecture
    inputs (8 CST + alpha, standardised) -> shared trunk, 3 x 128 swish
      -> lift head (linear)                          -> CL
      -> drag head (trunk features + predicted CL, 64 swish -> 1) -> log10 CD
    Feeding CL into the drag head mirrors the drag polar, CD ~ CD0 + k CL^2.

Loss
    MSE(CL) + Huber(log10 CD) + small L2 on the weights + lam * physics
    physics = mean( relu(SLOPE_FLOOR - dCL/dalpha)^2 ) / SLOPE_FLOOR^2
    dCL/dalpha is computed exactly with forward-mode autodiff (jax.jvp) at collocation points:
    training geometries at random alpha in [-4, 8] deg. lam = 0 gives the plain network.

Training
    Adam with cosine learning-rate decay, batch 256; the weights with the lowest validation loss
    (checked every 5 epochs) are kept (early stopping without stopping).
"""
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .config import ALPHA_RANGE, CST, FEATS, SLOPE_FLOOR, TARGETS


# ----------------------------------------------------------------------------- network
def init_params(key, n_in=9, width=128, depth=3, dwidth=64):
    """He-initialised weights for the trunk, the lift head and the two-layer drag head."""
    def dense(k, i, o):
        return {"W": jax.random.normal(k, (i, o)) * np.sqrt(2.0 / i), "b": jnp.zeros(o)}
    ks = jax.random.split(key, depth + 3)
    trunk, i = [], n_in
    for j in range(depth):
        trunk.append(dense(ks[j], i, width))
        i = width
    return {"trunk": trunk, "cl": dense(ks[depth], width, 1),
            "cd1": dense(ks[depth + 1], width + 1, dwidth), "cd2": dense(ks[depth + 2], dwidth, 1)}


def forward(p, x):
    """Standardised inputs -> (standardised CL, standardised log10 CD)."""
    h = x
    for l in p["trunk"]:
        h = jax.nn.swish(h @ l["W"] + l["b"])
    cl = (h @ p["cl"]["W"] + p["cl"]["b"])[..., 0]
    h2 = jax.nn.swish(jnp.concatenate([h, cl[..., None]], -1) @ p["cd1"]["W"] + p["cd1"]["b"])
    return cl, (h2 @ p["cd2"]["W"] + p["cd2"]["b"])[..., 0]


# ----------------------------------------------------------------------------- loss
def make_fns(sc, lam, l2=1e-5):
    """Build the training loss, the validation (data) loss and the lift-slope function.

    sc = (x mean, x std, y mean, y std) used for standardisation, as float32 arrays.
    """
    xm, xs, ym, ys = sc
    tangent = jnp.zeros(9).at[8].set(1.0)          # direction of alpha in input space
    to_phys = ys[0] / xs[8]                        # standardised slope -> dCL/dalpha per degree

    def slope(p, x):
        """Exact dCL/dalpha (per degree) at standardised inputs x."""
        return jax.jvp(lambda z: forward(p, z)[0], (x,), (jnp.broadcast_to(tangent, x.shape),))[1] * to_phys

    def data_loss(p, x, y):
        cl, cd = forward(p, x)
        return jnp.mean((cl - y[:, 0]) ** 2) + jnp.mean(optax.huber_loss(cd, y[:, 1], delta=1.0))

    def loss(p, xb, yb, xc):
        reg = l2 * sum(jnp.sum(l["W"] ** 2) for l in jax.tree_util.tree_leaves(
            p, is_leaf=lambda t: isinstance(t, dict) and "W" in t))
        phys = jnp.mean(jax.nn.relu(SLOPE_FLOOR - slope(p, xc)) ** 2) / SLOPE_FLOOR ** 2
        return data_loss(p, xb, yb) + reg + lam * phys

    return loss, jax.jit(data_loss), jax.jit(slope)


# ----------------------------------------------------------------------------- training
def train(seed, lam, Xtr, Ytr, Xva, Yva, geoms_tr, sc, epochs=250, bs=256):
    """Train one network. All arrays are standardised. Returns (best params, slope function)."""
    k_init, k_run = jax.random.split(jax.random.PRNGKey(seed))
    p = init_params(k_init)
    steps = max(1, len(Xtr) // bs)
    opt = optax.adam(optax.cosine_decay_schedule(2e-3, epochs * steps, alpha=0.02))
    st = opt.init(p)
    loss, val_loss, slope = make_fns(sc, lam)
    xm, xs = sc[0], sc[1]
    G, Xj, Yj = jnp.asarray(geoms_tr), jnp.asarray(Xtr), jnp.asarray(Ytr)

    @jax.jit
    def epoch(p, st, k):
        k1, k2, k3 = jax.random.split(k, 3)
        perm = jax.random.permutation(k1, len(Xj))[: steps * bs].reshape(steps, bs)   # data batches
        gi = jax.random.randint(k2, (steps, bs), 0, G.shape[0])                       # collocation shapes
        al = jax.random.uniform(k3, (steps, bs), minval=ALPHA_RANGE[0], maxval=ALPHA_RANGE[1])  # and angles

        def step(c, inp):
            p, st = c
            idx, g, a = inp
            xc = jnp.concatenate([G[g], ((a - xm[8]) / xs[8])[:, None]], 1)
            gr = jax.grad(loss)(p, Xj[idx], Yj[idx], xc)
            up, st = opt.update(gr, st, p)
            return (optax.apply_updates(p, up), st), None
        return jax.lax.scan(step, (p, st), (perm, gi, al))[0]

    best, best_p = np.inf, p
    for e in range(epochs):
        k_run, k = jax.random.split(k_run)
        p, st = epoch(p, st, k)
        if e % 5 == 4 or e == epochs - 1:              # keep the best validation checkpoint
            v = float(val_loss(p, Xva, Yva))
            if v < best:
                best, best_p = v, p
    return best_p, slope


class NeuralNet:
    """scikit-learn-style wrapper, so the network plugs into the same evaluation code as the trees.

    lam = 0 -> plain neural network; lam > 0 -> PINN with the lift-slope penalty.
    """

    def __init__(self, lam=0.0, seed=0, epochs=250):
        self.lam, self.seed, self.epochs = lam, seed, epochs

    def fit(self, tr, va):
        xm, xs = tr[FEATS].values.mean(0), tr[FEATS].values.std(0) + 1e-9
        ym, ys = tr[TARGETS].values.mean(0), tr[TARGETS].values.std(0)
        self.scale = (xm, xs, ym, ys)
        sc = tuple(jnp.asarray(v, dtype=jnp.float32) for v in self.scale)
        nx = lambda df: jnp.asarray((df[FEATS].values - xm) / xs, dtype=jnp.float32)
        ny = lambda df: jnp.asarray((df[TARGETS].values - ym) / ys, dtype=jnp.float32)
        geoms_tr = ((tr.drop_duplicates("geom")[CST].values - xm[:8]) / xs[:8]).astype(np.float32)
        self.params, self._slope = train(self.seed, self.lam, nx(tr), ny(tr), nx(va), ny(va),
                                         geoms_tr, sc, self.epochs)
        return self

    def _x(self, X):
        xm, xs, _, _ = self.scale
        return jnp.asarray((np.asarray(X) - xm) / xs, dtype=jnp.float32)

    def predict(self, X):
        """Raw inputs (n, 9) -> (n, 2) array of [CL, log10 CD]."""
        _, _, ym, ys = self.scale
        cl, cd = forward(self.params, self._x(X))
        return np.stack([np.asarray(cl), np.asarray(cd)], 1) * ys + ym

    def lift_slope(self, X):
        """Exact dCL/dalpha per degree at raw inputs X."""
        if not hasattr(self, "_slope"):
            self._slope = make_fns(tuple(jnp.asarray(v, dtype=jnp.float32) for v in self.scale), self.lam)[2]
        return np.asarray(self._slope(self.params, self._x(X)))

    # ------------------------------------------------------------------ saving
    def save(self, path):
        state = dict(lam=self.lam, seed=self.seed, epochs=self.epochs, scale=self.scale,
                     params=jax.tree_util.tree_map(np.asarray, self.params))
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            s = pickle.load(f)
        m = cls(s["lam"], s["seed"], s["epochs"])
        m.scale, m.params = s["scale"], jax.tree_util.tree_map(jnp.asarray, s["params"])
        return m


# ----------------------------------------------------------------------------- plain MLPs
# Used only by the drag-model comparison and the data-cleaning experiment.
def mlp_init(key, sizes):
    def dense(k, i, o):
        return {"W": jax.random.normal(k, (i, o)) * np.sqrt(2.0 / i), "b": jnp.zeros(o)}
    return [dense(k, a, b) for k, a, b in zip(jax.random.split(key, len(sizes) - 1), sizes[:-1], sizes[1:])]


def mlp(p, x):
    for l in p[:-1]:
        x = jax.nn.swish(x @ l["W"] + l["b"])
    return x @ p[-1]["W"] + p[-1]["b"]


def f_mlp(p, x):
    """Single-output MLP (separate drag network)."""
    return mlp(p, x)[:, 0]


def f_poly(p, x):
    """Polynomial head: the MLP maps the 8 CST coefficients to a cubic in alpha."""
    c, a = mlp(p, x[:, :8]), x[:, 8]
    return c[:, 0] + c[:, 1] * a + c[:, 2] * a ** 2 + c[:, 3] * a ** 3


def fit_jax(pred_fn, p, Xtr, ytr, Xva, yva, seed, epochs=250, bs=256, l2=1e-5):
    """Train a single-output network with Huber loss; returns the best-validation parameters."""
    steps = len(Xtr) // bs
    opt = optax.adam(optax.cosine_decay_schedule(2e-3, epochs * steps, alpha=0.02))
    st = opt.init(p)
    Xtr, ytr = jnp.asarray(Xtr), jnp.asarray(ytr)

    def loss(p, x, y):
        return jnp.mean(optax.huber_loss(pred_fn(p, x), y, delta=1.0)) + l2 * sum(jnp.sum(l["W"] ** 2) for l in p)

    @jax.jit
    def epoch(p, st, k):
        perm = jax.random.permutation(k, len(Xtr))[: steps * bs].reshape(steps, bs)

        def step(c, idx):
            p, st = c
            u, st = opt.update(jax.grad(loss)(p, Xtr[idx], ytr[idx]), st, p)
            return (optax.apply_updates(p, u), st), None
        return jax.lax.scan(step, (p, st), perm)[0]

    vl = jax.jit(lambda p: jnp.mean(optax.huber_loss(pred_fn(p, Xva), yva, delta=1.0)))
    key, best, bp = jax.random.PRNGKey(seed + 77), np.inf, p
    for e in range(epochs):
        key, k = jax.random.split(key)
        p, st = epoch(p, st, k)
        if e % 5 == 4:
            v = float(vl(p))
            if v < best:
                best, bp = v, p
    return bp
