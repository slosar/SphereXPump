"""Shared pieces of the paper figures (scripts/paper/fig_*.py). Output directory: Paper/figures (the soft link
`Paper` in the repository root points to the LaTeX directory of the paper)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)                                # for spherexpump
OUT = os.path.join(ROOT, "Paper", "figures")
XKH = os.path.join(ROOT, "reports", "nn_prod", "data", "xkern_h")
S8D = os.path.join(ROOT, "reports", "nn_sigma8", "data")
RF = os.path.join(S8D, "response_fit")                  # Gaussian response fits: bands, covariances, fits without and with the prior
S8G = os.path.join(S8D, "gauss")                        # sigma_8 products made with the Gaussian kernels
WIDTH = 6.3                                             # inches: text width of the JCAP style
BLUE, ORANGE, GREEN, YELLOW, PINK, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#ee7fac", "#6a4ce2"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
RUNS = [("lam0ft_s0", "no penalty"), ("lam3ft_s0", r"penalty $\lambda=3$")]
NARROW = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
BROAD = [1.5, 2.0, 2.5]
SIGW = 0.05
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "legend.frameon": False, "figure.facecolor": "white", "savefig.dpi": 300, "pdf.fonttype": 42,
    "mathtext.fontset": "cm", "font.family": "serif",
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, name)
    fig.savefig(f)
    plt.close(fig)
    print("wrote", f)


def jk(x):
    return np.sqrt((len(x) - 1) / len(x) * ((x - x.mean(0)) ** 2).sum(0))


def response(area, key, run, suffix=""):
    """Kernel of one map on one area: z, R, error (jackknife and alpha one error higher), R before the correction,
    jackknife error alone."""
    S = json.load(open(os.path.join(XKH, f"response_{area}{suffix}.json")))
    J = np.load(os.path.join(XKH, f"response_{area}{suffix}_jk.npz"))
    m = S["maps"][key]
    i = m["runs"].index(run)
    R, Rhi, Rj = np.array(m["R"])[i], np.array(m["R_hi"])[i], J[f"R_{key}"][:, i].astype(np.float64)
    return dict(z=np.array(m["z"]), z0=m["z0"], sig=m["sigma_z"], R=R, err=np.hypot(jk(Rj), Rhi - R), ejk=jk(Rj), d=np.array(m["d"])[i],
                alpha=(S["alpha"], S["alpha_err"]))


def combine(a, b):
    """Inverse-variance mean of the kernels of two independent areas (weights from the jackknife errors)."""
    wa, wb = 1 / a["ejk"] ** 2, 1 / b["ejk"] ** 2
    w = wa + wb
    out = dict(a)
    for k in ("R", "d"):
        out[k] = (wa * a[k] + wb * b[k]) / w
    out["ejk"] = 1 / np.sqrt(w)
    # the part of the error from alpha is common to the two areas
    ea, eb = np.sqrt(np.maximum(a["err"] ** 2 - a["ejk"] ** 2, 0)), np.sqrt(np.maximum(b["err"] ** 2 - b["ejk"] ** 2, 0))
    out["err"] = np.hypot(out["ejk"], (wa * ea + wb * eb) / w)
    return out


def height(x):
    """Height of the target window (convolved with the slice) fitted to a kernel."""
    g = np.exp(-0.5 * ((x["z"] - x["z0"]) / np.hypot(x["sig"], SIGW)) ** 2)
    w = 1.0 / x["ejk"] ** 2
    return (w * g * x["R"]).sum() / (w * g * g).sum()


def target(x, zf):
    return np.exp(-0.5 * ((zf - x["z0"]) / np.hypot(x["sig"], SIGW)) ** 2)
