"""Optional: regenerate data/XFOIL_AIRFOIL_DATA_Re1e5.csv with XFOIL.

* Building XFOIL: Ubuntu's `xfoil` package aborts on any floating-point exception, which its
  boundary-layer solver triggers routinely, so build_xfoil() compiles XFOIL 6.99 from Ubuntu's
  source package without that flag (Linux / Colab, needs root).
* Geometry: each airfoil is rebuilt from its 8 CST coefficients exactly as the dataset's
  CST_airfoil_fit.m does: coefficients 1-4 lower surface, 5-8 upper surface, N1 = 0.5, N2 = 1,
  cubic Bernstein basis, zero trailing-edge thickness, 200 cosine-spaced points per surface.
* XFOIL settings: Re = 1e5, M = 0, Ncrit = 9, 160 panels, up to 150 iterations. The sweep goes
  alpha = 0 -> 8 deg, then -1 -> -4 deg, each point starting from the previous converged one.
  Unconverged points are left out.
"""
import os
import subprocess
import tempfile
import time
from math import comb

import numpy as np
import pandas as pd

from .config import CST, XFOIL_CSV

BUILD_SCRIPT = r"""
set -e
apt-get -qq update
apt-get -qq install -y gfortran libx11-dev dpkg-dev > /dev/null
sed -i 's/^# deb-src/deb-src/' /etc/apt/sources.list 2>/dev/null || true
sed -i 's/^Types: deb$/Types: deb deb-src/' /etc/apt/sources.list.d/*.sources 2>/dev/null || true
apt-get -qq update
mkdir -p /opt/xfsrc && cd /opt/xfsrc && apt-get source -qq xfoil > /dev/null
cd /opt/xfsrc/xfoil-*/plotlib && make > /dev/null 2>&1
cd ../bin && sed -i 's/^CHK = .*/CHK = -fallow-argument-mismatch/' Makefile
rm -f *.o && FFLAGS="-O2" make xfoil PLTLIB="-lX11" > /dev/null 2>&1
cp xfoil /usr/local/bin/xfoil
"""


def build_xfoil():
    """Compile XFOIL into /usr/local/bin/xfoil (Ubuntu / Colab). Returns the binary path."""
    r = subprocess.run(["bash", "-c", BUILD_SCRIPT], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    return "/usr/local/bin/xfoil"


def cst_surface(w, x):
    """Class-shape transformation surface with N1 = 0.5, N2 = 1."""
    n = len(w) - 1
    return np.sqrt(x) * (1 - x) * sum(w[j] * comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(n + 1))


def cst_coords(c, npts=200):
    """Airfoil coordinates in Selig order (upper TE -> LE -> lower TE) from 8 CST coefficients."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, npts)))
    yl, yu = cst_surface(c[:4], x), cst_surface(c[4:], x)
    return np.concatenate([x[::-1], x[1:]]), np.concatenate([yu[::-1], yl[1:]])


def run_xfoil(c, workdir, xfoil_bin="xfoil", re=1e5, ncrit=9):
    """Polar (list of dicts AoA, Cl, Cd) for one airfoil; empty if XFOIL fails or times out."""
    X, Y = cst_coords(np.asarray(c, float))
    af, pol = os.path.join(workdir, "af.dat"), os.path.join(workdir, "polar.txt")
    np.savetxt(af, np.column_stack([X, Y]), header="cst", comments="", fmt="%.7f")
    if os.path.exists(pol):
        os.remove(pol)
    cmd = "\n".join(["PLOP", "G F", "", f"LOAD {af}", "PANE", "OPER", f"VISC {re:.0f}", "M 0", "ITER 150",
                     "VPAR", f"N {ncrit}", "", "PACC", pol, "", *[f"A {a}" for a in range(0, 9)], "INIT",
                     *[f"A {a}" for a in range(-1, -5, -1)], "PACC", "", "QUIT", ""])
    try:
        subprocess.run([xfoil_bin], input=cmd, text=True, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return []
    if not os.path.exists(pol):
        return []
    out = []
    for line in open(pol).read().splitlines()[12:]:
        p = line.split()
        if len(p) >= 3:
            out.append(dict(AoA=float(p[0]), Cl=float(p[1]), Cd=float(p[2])))
    return out


def _worker(args):
    rows_in, xbin = args
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for fname, c in rows_in:
            for r in run_xfoil(c, tmp, xbin):
                out.append(dict(Filename=fname, AoA=r["AoA"], **dict(zip(CST, c)), Cl=r["Cl"], Cd=r["Cd"]))
    return out


def generate_xfoil_csv(cfd, path=XFOIL_CSV, xfoil_bin="xfoil", limit=None, workers=None):
    """Run XFOIL for every unique CFD geometry in parallel and write the CSV."""
    from multiprocessing import Pool
    u = cfd.drop_duplicates(subset=CST)
    if limit:
        u = u.head(limit)
    items = list(zip(u.Filename, u[CST].values.tolist()))
    workers = workers or os.cpu_count()
    chunks = [(items[i::workers * 8], xfoil_bin) for i in range(workers * 8)]
    t0, rows = time.time(), []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_worker, chunks)):
            rows += r
            print(f"\r{k + 1}/{len(chunks)} chunks, {len(rows)} points, {time.time() - t0:.0f}s", end="")
    df = pd.DataFrame(rows).sort_values(["Filename", "AoA"])
    df = df[df.Cd > 0]
    df.to_csv(path, index=False)
    print(f"\nwrote {path}: {len(df)} points")
    return df
