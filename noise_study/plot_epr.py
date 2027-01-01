"""Figures from results_epr/epr_sweep.csv (run the full sweep_epr.py first).

    python plot_epr.py                 # fidelity without ZNE
    python plot_epr.py --metric zne    # after Richardson extrapolation
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from sweep_epr import MAX_NOISE, OUTPUT_DIR

COLORS = {"telegate": "#257de0", "block_swap": "#f47230"}
NAMES = {"telegate": "Telegate", "block_swap": "Block SWAP"}
DIVERGING = LinearSegmentedColormap.from_list("d", [COLORS["telegate"], "#f0f0f0", COLORS["block_swap"]])
LABELS = {"1q": ("1Q gate error (%)", 100), "2q": ("2Q gate error (%)", 100), "spam": ("Readout error (%)", 100),
          "decoherence": ("1/T (1/us), DD on", 1), "combined": ("All errors (% of maximum), DD on", 100)}
COMBINED_ROW = 0.1    # combined-noise level used in the overview figure

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "text.color": "#191919",
                     "axes.labelcolor": "#444444", "xtick.color": "#666666", "ytick.color": "#666666"})


def load(metric):
    with open(f"{OUTPUT_DIR}/epr_sweep.csv") as f:
        return {(r["noise"], r["architecture"], int(r["degree"]), float(r["noise_value"]), float(r["epr_fidelity"])):
                float(r[metric]) for r in csv.DictReader(f)}


def axis(data, kind, position):
    return sorted({k[position] for k in data if k[0] == kind})


def heatmap(ax, grid, xs, ys, limit=0.3):
    """Cells are Block SWAP minus Telegate, in percentage points."""
    im = ax.imshow(grid, cmap=DIVERGING, vmin=-limit, vmax=limit, origin="lower", aspect="auto")
    ax.set_xticks(range(0, len(xs), 2), [f"{x:.2f}" for x in xs[::2]])
    ax.set_yticks(range(len(ys)), ys)
    ax.set_xlabel("EPR fidelity")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{100 * v:+.0f}", ha="center", va="center", fontsize=7, color="#191919")
    ax.spines[:].set_visible(False)
    return im


def overview(data, metric):
    eprs, degrees = axis(data, "combined", 4), axis(data, "combined", 2)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, level, title in ((axes[0], 0.0, "Only the EPR pairs are noisy"),
                             (axes[1], COMBINED_ROW, f"All local errors at {COMBINED_ROW:.0%} of maximum")):
        for arch in NAMES:
            y = [data["combined", arch, 0, level, e] for e in eprs]
            ax.plot(eprs, y, color=COLORS[arch], lw=2, marker="o", ms=5, label=NAMES[arch])
        ax.set(ylim=(0, 1.02), xlabel="EPR fidelity", title=title)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("QFT output fidelity (exact QFT, degree 0)")
    grid = np.array([[data["combined", "block_swap", d, COMBINED_ROW, e] - data["combined", "telegate", d, COMBINED_ROW, e]
                      for e in eprs] for d in degrees])
    im = heatmap(axes[2], grid, eprs, degrees)
    axes[2].set(ylabel="AQFT approximation degree", title="Block SWAP minus Telegate (points), same noise")
    fig.colorbar(im, ax=axes[2], format=lambda v, _: f"{100 * v:+.0f}").outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/epr_overview_{metric}.png", dpi=180)


def differences(data, metric, degree=0):
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.4), layout="constrained")
    for ax, kind in zip(axes, [*MAX_NOISE, "combined"]):
        eprs, values = axis(data, kind, 4), axis(data, kind, 3)
        label, factor = LABELS[kind]
        grid = np.array([[data[kind, "block_swap", degree, v, e] - data[kind, "telegate", degree, v, e]
                          for e in eprs] for v in values])
        im = heatmap(ax, grid, eprs, [f"{v * factor:g}" for v in values])
        ax.set(ylabel=label)
    fig.suptitle(f"Block SWAP minus Telegate, output fidelity in percentage points (degree {degree})")
    fig.colorbar(im, ax=axes, format=lambda v, _: f"{100 * v:+.0f}", pad=0.01).outline.set_visible(False)
    fig.savefig(f"{OUTPUT_DIR}/epr_differences_deg{degree}_{metric}.png", dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metric", choices=["raw", "zne"], default="raw")
    metric = p.parse_args().metric
    table = load(metric)
    overview(table, metric)
    differences(table, metric)
    print(f"wrote 2 figures to {OUTPUT_DIR}/")
