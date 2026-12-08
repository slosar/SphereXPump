"""Plot the paired validation and response fits from the median-removal experiment.

Run on the directory with fit_{prod,prodh,...}.npz and comparisons/paired_z*.npz.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sets", nargs=2, required=True, help="names of the two unfiltered sets")
    args = parser.parse_args()
    root = args.directory
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    rows = []
    for col, (z0, baseline, new) in enumerate(zip((.6, 1.5), ("prod", "prodh"), args.sets)):
        tag = f"z{round(1000*z0):04d}"
        ax = axes[0,col]
        for name, lab, color in [(baseline, "Median subtracted", "C0"), (new, "Median retained", "C1")]:
            with np.load(root / f"fit_{name}.npz") as f:
                i = list(f["maps"]).index(f"{tag}_lam3ft_s0")
                iz = np.argmin(abs(f["nodes"] - z0))
                # Network output amplitudes are arbitrary. A common per-curve
                # reference exposes changes of shape and keeps the sign of tails.
                scale = f["R"][i,iz]
                if scale == 0:
                    raise ValueError(f"{name}: zero fitted response at the target redshift")
                curve = f["r"][i] / np.interp(z0, f["z"], f["r"][i])
                ax.plot(f["z"], curve, color=color, label=lab)
                jk = f["R_jk"][:,i]
                ratio = jk/jk[:,iz,None]
                err = ratio.std(0) * np.sqrt(len(jk)-1)
                ax.errorbar(f["nodes"], f["R"][i]/scale, err, fmt=".", ms=2, lw=.5, color=color)
        ax.axhline(0, color=".7", lw=.6)
        ax.set(title=rf"$z_0={z0}$", xlabel="Redshift", ylabel=r"$R(z)/R(z_0)$")
        if col == 0:
            ax.legend(frameon=False)
        ax = axes[1,col]
        results = json.loads((root / "comparisons" / f"comparison_{tag}.json").read_text())
        with np.load(root / "comparisons" / f"paired_{tag}.npz") as f:
            ell = (f["edges"][1:] + f["edges"][:-1]-1)/2
        for stage, lab in [("lam0ft_s0","Without penalty"),("lam3ft_s0","With penalty")]:
            v = results[stage]
            rows.append(f"| {z0} | {lab} | {v['control']:.4f} | {v['brightness']:.4f} "
                        f"| {v['change']:+.4f} ± {v['paired_error']:.4f} |")
            ax.plot(ell, v["band_change"], ".-", label=lab)
        ax.axhline(0, color=".5", lw=.6)
        ax.set(xlabel=r"Multipole $\ell$", ylabel="Validation correlation change\n(retained minus subtracted)")
        if col == 0:
            ax.legend(frameon=False)
    fig.savefig(root / "median_comparison.png", dpi=180)
    report = [
        "# Effect of retaining the local SPHEREx median",
        "",
        "Validation correlations use the same angular bands, target, weights and sky for both maps. "
        "The uncertainty on the difference comes from deleting the same sky cell from both measurements.",
        "",
        "| Target redshift | Fine-tuning | Median subtracted | Median retained | Change |",
        "|---:|---|---:|---:|---:|",
        *rows, "",
        "Both runs use production seed 0. The errors quantify sky sampling at fixed trained weights. "
        "They exclude variation across independent training seeds.",
        "",
        "![DESI response and change in validation correlation](median_comparison.png)",
    ]
    (root / "median_comparison.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
