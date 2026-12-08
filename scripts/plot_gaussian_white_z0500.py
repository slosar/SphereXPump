"""Plot the profiled white cross-power in the selected z0=0.5 Gaussian fit."""
import argparse
import json
from pathlib import Path

import numpy as np

from gaussian_response_z0500 import LABEL, OUT, Theory, curve, fig, jk_err, optimize, sr


def main(bands):
    fit = json.loads((OUT / "data/gaussian_response_z0500.json").read_text())
    row = next(r for r in reversed(fit["grid"]) if r["retained"])
    theory = Theory(nonlinear=False)
    with np.load(bands / "bands_-1.npz") as full:
        templates = sr.templates(full, theory)
        tracers = np.array([t[0] for t in templates])
        nodes = np.concatenate([full[f"{tr}_z"] for tr in sr.TRACERS])
        regions = int(full["regions"])
    signal = [density + fit["alpha"] * mag for _, _, density, mag in templates]
    data, windows = [], []
    for j in range(-1, regions):
        with np.load(bands / f"bands_{j}.npz") as f:
            im = list(f["maps"]).index(LABEL)
            assert int(f["delete"]) == j
            spectra = [cl[im] for tr in sr.TRACERS for cl in f[f"{tr}_cl"]]
            data.append(np.concatenate([cl[sel] for cl, (_, sel, _, _) in
                                        zip(spectra, templates, strict=True)]))
            windows.append([f[f"{tr}_bpw"][sel] for tr, sel, _, _ in templates])

    errors = jk_err(np.asarray(data[1:]))
    cuts = np.cumsum([len(win) for win in windows[0]])[:-1]
    levels = []
    for j, (bands_j, win_j) in enumerate(zip(data, windows, strict=True)):
        # In each slice, regress the whitened data and signal templates on the
        # windowed constant. Their coefficients give N_j for any response curve.
        intercepts, slopes, projected_ops, projected_data = [], [], [], []
        design = [win @ model for win, model in zip(win_j, signal, strict=True)]
        for obs, err, op, win in zip(np.split(bands_j, cuts), np.split(errors, cuts),
                                     design, win_j, strict=True):
            v = win.sum(axis=1) / err
            y, h = obs / err, op / err[:, None]
            weight = v / (v @ v)
            intercepts.append(weight @ y)
            slopes.append(weight @ h)
            projected_ops.append(h - np.outer(v, slopes[-1]))
            projected_data.append(y - v * intercepts[-1])

        h, y = np.vstack(projected_ops), np.concatenate(projected_data)
        if j == 0:
            response = curve(theory.z, row)
        else:
            # Keep the selected centre and magnification calibration fixed.
            # Refit width and amplitude on every delete-one sky footprint.
            mu, widths = np.array(row["centre"]), np.array(row["width"])
            trials = [optimize(theory.z, h, y, mu, start, False, (nodes[0], nodes[-1]))
                      for start in (widths, .04 * (1 + mu), np.ones_like(mu))]
            _, mu, widths, amps = min(trials, key=lambda x: x[0])
            response = curve(theory.z, dict(centre=mu, width=widths, amplitude=amps))
        white = np.asarray(intercepts) - np.asarray(slopes) @ response
        if j == 0:
            model = np.concatenate([op @ response + val * win.sum(axis=1)
                                    for op, val, win in zip(design, white, win_j, strict=True)])
            np.testing.assert_allclose(np.sum(((model - bands_j) / errors)**2), row["chi2"])
        levels.append(white)

    values, scatter = levels[0], jk_err(np.asarray(levels[1:]))
    output = [dict(tracer=tr, z=z, N=n, jk_error=e)
              for tr, z, n, e in zip(tracers, nodes, values, scatter, strict=True)]
    (OUT / "data/gaussian_white_z0500.json").write_text(json.dumps(output, indent=2) + "\n")
    plot, (ax, zoom) = fig.plt.subplots(2, 1, figsize=(8, 5.7), constrained_layout=True,
                                         gridspec_kw={"height_ratios": [1.35, 1]})
    ax.axhline(0, color=".45", lw=.9)
    for tr, color, marker in zip(sr.TRACERS, (fig.BLUE, fig.ORANGE, fig.VIOLET), ("o", "s", "^")):
        sel = tracers == tr
        ax.errorbar(nodes[sel], values[sel] * 1e6, yerr=scatter[sel] * 1e6,
                    fmt=marker, markersize=4, color=color, capsize=2, label=tr.replace("_", " "))
    ax.set(xlabel="DESI slice redshift", ylabel=r"White cross-power $10^6 N_j$",
           title=r"White cross-power by DESI slice for the $z_0=0.5$ one-Gaussian fit")
    ax.set_xticks(np.arange(0, 3.1, .25))
    ax.legend(ncol=3, fontsize=9)
    qso = tracers == "QSO"
    zoom.axhline(0, color=".45", lw=.9)
    zoom.errorbar(nodes[qso], values[qso] * 1e6, yerr=scatter[qso] * 1e6,
                  fmt="^", markersize=4, color=fig.VIOLET, capsize=2)
    zoom.set(xlabel="DESI slice redshift", ylabel=r"White cross-power $10^6 N_j$",
             title="QSO slices on an expanded vertical scale")
    plot.savefig(OUT / "gaussian_white_z0500.png", dpi=180)
    fig.plt.close(plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bands", type=Path)
    main(parser.parse_args().bands)
