"""Diagram of the fiducial network (spherexpump/nn/model.py with
--block conv3 --nfeat 32 --width 32,64,64,64 --stars 0 --outlier 0) and of the training loss.

    python scripts/make_arch_plot.py reports/nn_z0500
    python scripts/make_arch_plot.py Paper/figures paper      # the production set, for the paper: network.pdf

The layer sizes below are those of model.py; the parameter counts are computed here from them and
must add up to n_params of the run's config.json (90,209)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
BLUE, BLUE_F = "#2a78d6", "#dce9f9"
ORANGE, ORANGE_F = "#eb6834", "#fbe4d9"
GREY_F = "#f1f0ec"

NIN, WIDTH, KERN, STRIDE, NFEAT, BW, NAUX = 4, (32, 64, 64, 64), (5, 5, 5, 3), (1, 2, 2, 2), 32, 32, 3
LEN = [102]
for s in STRIDE:
    LEN.append((LEN[-1] - 1) // s + 1)                  # padding k // 2: 102, 102, 51, 26, 13
P_CONV = [(([NIN] + list(WIDTH))[i] * k + 1) * WIDTH[i] for i, k in enumerate(KERN)]
P_LIN = (LEN[-1] * WIDTH[-1] + 1) * NFEAT
P_B1, P_B2 = (NFEAT * 9 + 1) * BW, (BW * 9 + 1) * BW
P_H1, P_H2 = (BW + NAUX + 1) * BW, BW + 1
P_SPEC, P_BLOCK = sum(P_CONV) + P_LIN, P_B1 + P_B2 + P_H1 + P_H2
assert P_SPEC + P_BLOCK == 90209, P_SPEC + P_BLOCK


def main():
    out = sys.argv[1]
    paper = len(sys.argv) > 2 and sys.argv[2] == "paper"       # the production set, larger type, PDF (network.pdf)
    fs = 1.0                                                # the paper shows the figure sideways on a full page
    fig, ax = plt.subplots(figsize=(14.5, 9.6))
    ax.set_xlim(0, 145)
    ax.set_ylim(0, 96)
    ax.set_aspect("equal")
    ax.axis("off")

    def text(x, y, s, size=8.5, color=INK, ha="center", va="center", **kw):
        ax.text(x, y, s, fontsize=size * fs, color=color, ha=ha, va=va, linespacing=1.25, **kw)

    def tensor(x, yc, w, h, label, fc=BLUE_F, ec=BLUE):
        ax.add_patch(Rectangle((x, yc - h / 2), w, h, fc=fc, ec=ec, lw=1.1))
        text(x + w / 2, yc - h / 2 - 1.0, label, va="top")
        return x, x + w

    def grid(x, yc, size, label):
        ax.add_patch(Rectangle((x, yc - size / 2), size, size, fc=BLUE_F, ec=BLUE, lw=1.1))
        for i in range(1, 8):
            ax.plot([x + i * size / 8] * 2, [yc - size / 2, yc + size / 2], color=BLUE, lw=0.4)
            ax.plot([x, x + size], [yc - size / 2 + i * size / 8] * 2, color=BLUE, lw=0.4)
        text(x + size / 2, yc - size / 2 - 1.0, label, va="top")
        return x, x + size

    def arrow(x0, x1, y, top="", bottom="", **kw):
        ax.add_patch(FancyArrowPatch((x0 + 0.6, y), (x1 - 0.6, y), arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.1, **kw))
        if top:
            text((x0 + x1) / 2, y + 1.0, top, va="bottom")
        if bottom:
            text((x0 + x1) / 2, y - 1.0, bottom, va="top", color=INK2, size=8)

    def elbow(pts, **kw):
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=INK2, lw=1.1, solid_capstyle="butt", **kw)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.1,
                                     shrinkA=0, shrinkB=1, **kw))

    def box(x0, x1, y0, y1, s, fc=GREY_F, ec=INK2, size=8.5):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=0.9))
        text((x0 + x1) / 2, (y0 + y1) / 2, s, size=size)

    def title(y, s, sub):
        text(1, y, s, size=10.5, ha="left", weight="bold")
        text(1, y - 2.4, sub, size=8.5, ha="left", color=INK2)

    # ---------------------------------------------------------------- 1. spectral network
    title(94, "1. Spectral network: one 12.9\" pixel, along wavelength",
          f"the same weights for every pixel of the sky · {P_SPEC:,} parameters")
    yA = 77.5
    box(1, 33.5, yA - 9.5, yA + 9.5, "")
    text(2.2, yA + 7.6, "inputs: 4 values per channel", size=8.5, ha="left", weight="bold")
    text(2.2, yA - 1.4,
         "• asinh(flux / 3): flux minus the median\n   of its 13.7' cell, in units of the\n   channel noise\n"
         "• sqrt(NHITS / 9)\n"
         "• valid: NHITS > 0 and not one of the\n   5 bad channels\n"
         "• log wavelength, scaled to −1 … 1\n"
         "the first two are zero where not valid", size=8, ha="left")
    hs = [18.0 * n / 102 for n in LEN]
    ws = [1.0] + [0.085 * c for c in WIDTH]
    xs = [38.0, 54.0, 71.0, 88.5, 106.5]
    ends = []
    for i in range(5):
        ch = NIN if i == 0 else WIDTH[i - 1]
        ends.append(tensor(xs[i], yA, ws[i], hs[i], f"{ch} × {LEN[i]}"))
    arrow(33.5, ends[0][0], yA)
    for i in range(4):
        arrow(ends[i][1], ends[i + 1][0], yA, f"conv, kernel {KERN[i]}\nstride {STRIDE[i]}, GELU", f"{P_CONV[i]:,} par.")
    f0, f1 = tensor(126.0, yA, 1.0, 6.0, f"{NFEAT} features\nof the pixel")
    arrow(ends[4][1], f0, yA, f"flatten ({LEN[-1] * WIDTH[-1]})\nlinear, GELU", f"{P_LIN:,} par.")
    text(38.5, yA - 12.6, "0.75 to 5 µm", size=7.5, color=INK2)
    text(137.5, yA + 1.2, "no pooling over\nwavelength: the\nposition of a feature\n(the redshift) is kept", size=7.5, color=INK2)

    # ---------------------------------------------------------------- 2. block network
    title(61.5, "2. Block network: one NSIDE-2048 pixel (1.72') = 8 × 8 image pixels",
          f"nothing reaches across blocks · {P_BLOCK:,} parameters")
    yB = 46.5
    g0 = grid(6, yB, 10, f"8 × 8 pixels\n× {NFEAT} features")
    elbow([(126.5, yA - 3 - 4.6), (126.5, 55.3), (11, 55.3), (11, yB + 5)])
    text(124.5, 56.2, "the features of the 64 pixels of the block", size=8, color=INK2, ha="right")
    g1 = grid(34, yB, 10, f"8 × 8 × {BW}")
    arrow(g0[1], g1[0], yB, "conv 3 × 3\nzero padding, GELU", f"{P_B1:,} par.")
    g2 = grid(62, yB, 10, f"8 × 8 × {BW}")
    arrow(g1[1], g2[0], yB, "conv 3 × 3\nzero padding, GELU", f"{P_B2:,} par.")
    v1 = tensor(86, yB, 1.0, 6.0, f"{BW}")
    arrow(g2[1], v1[0], yB, "mean over\nthe 64 pixels")
    v2 = tensor(99, yB, 1.0, 6.6, f"{BW + NAUX}")
    arrow(v1[1], v2[0], yB, "append")
    box(80, 113, 31.5, 37.0, "3 block values: log stellar density (set to 0),\nvalid fraction, mean NHITS / 10", size=8)
    elbow([(93, 37.0), (93, yB - 0.9)])
    v3 = tensor(116, yB, 1.0, 6.0, f"{BW}")
    arrow(v2[1], v3[0], yB, "linear, GELU", f"{P_H1:,} par.")
    v4 = tensor(131, yB, 1.0, 1.0, "")
    arrow(v3[1], v4[0], yB, "linear", f"{P_H2} par.")
    text(138.5, yB, "m: one value\nper block", size=8.5)

    # ---------------------------------------------------------------- 3. loss
    title(27.5, "3. Loss, in harmonic space (no parameters)",
          "full batch: every step uses all blocks of the training area" if paper else "full batch: every step uses all 6,850,685 training blocks")
    yC, h = 13.5, 4.2
    elbow([(131.5, yB - 0.5), (131.5, 29.5), (60, 29.5), (60, 22.2), (12, 22.2), (12, yC + h)])
    box(1, 23, yC - h, yC + h, "map m, NSIDE 2048\n13.8 million blocks\n11,342 deg²" if paper else "map m, NSIDE 2048\n9,739,242 blocks\n7,983 deg²", fc=ORANGE_F, ec=ORANGE)
    box(30, 54, yC - h, yC + h, "× completeness × mask\nof the training cells\n(226 of 324 cells)" if paper else "× completeness × mask of\nthe training cells (211 of\n299 NSIDE-8 cells)", fc=ORANGE_F, ec=ORANGE)
    box(61, 81, yC - h, yC + h, "spherical harmonic\ntransform: a$_{\\ell m}$,\n30 ≤ ℓ ≤ k$_{max}$χ(z$_0$)" if paper else "spherical harmonic\ntransform: a$_{\\ell m}$,\n30 ≤ ℓ ≤ 526", fc=ORANGE_F, ec=ORANGE)
    box(88, 113, yC - h, yC + h, ("r$_b$: correlation with\nthe target a$_{\\ell m}$ in\nbands of Δℓ = 50" if paper else "r$_b$: correlation coefficient\nwith the target a$_{\\ell m}$ in\n10 bands of Δℓ = 50"), fc=ORANGE_F, ec=ORANGE)
    box(120, 144, yC - h, yC + h, ("loss = − Σ$_b$ w$_b$ r$_b$\nw$_b$ ∝ modes × S / (S + N)" if paper else "loss = − Σ$_b$ w$_b$ r$_b$\nw$_b$ ∝ modes × S / (S + N)\nof the target"), fc=ORANGE_F, ec=ORANGE)
    for x0, x1 in ((23, 30), (54, 61), (81, 88), (113, 120)):
        arrow(x0, x1, yC)
    box(84, 117, 20.6, 26.2, "target: DESI DR1 tracers, Gaussian\nwindow in redshift around z$_0$" if paper else "target: DESI DR1 LRG overdensity, Gaussian\nwindow in redshift, z0 = 0.5, σ = 0.05", size=8)
    elbow([(100.5, 20.6), (100.5, yC + h)])
    elbow([(132, yC - h), (132, 5.2), (12, 5.2), (12, yC - h)], ls=(0, (4, 2.5)))
    text(72, 6.1, "gradient dL/dm by backpropagation through the transform; a second forward pass gives the gradient of the parameters" if paper else
         "gradient dL/dm by backpropagation through the transform; a second forward pass turns it into the gradient of the parameters",
         size=8, color=INK2, va="bottom")
    if paper:
        text(72.5, 1.6, f"{P_SPEC + P_BLOCK:,} parameters in total", size=8.5, color=INK2)
        fig.savefig(os.path.join(out, "network.pdf"), bbox_inches="tight", facecolor="white")
        print("wrote network.pdf")
        return
    text(72.5, 1.6, f"{P_SPEC + P_BLOCK:,} parameters in total · AdamW, learning rate 2 × 10⁻³ (10 steps of warm-up, cosine decay to 5%), "
                    "weight decay 10⁻⁴ · 300 steps · float16 autocast · 32 GPUs, 7.4 s per step",
         size=8, color=INK2)
    fig.savefig(os.path.join(out, "nn_15_architecture.png"), dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote nn_15_architecture.png", P_CONV, P_LIN, P_B1, P_B2, P_H1, P_H2, P_SPEC, P_BLOCK, LEN)


if __name__ == "__main__":
    main()
