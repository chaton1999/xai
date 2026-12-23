#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter

# ============================================================
# User settings
# ============================================================
FIGSIZE = (12.0, 9.0)
TITLE_FONTSIZE = 40
LABEL_FONTSIZE = 40
TICK_FONTSIZE = 40
LEGEND_FONTSIZE = 27
LINEWIDTH = 4.0
MARKERSIZE = 6.0
SPINE_WIDTH = 2.2
MAJOR_TICK_LENGTH = 10
MINOR_TICK_LENGTH = 5
TICK_WIDTH = 2.0

LEGEND_NCOL = 1

BASE_DIR = Path(".")
OUTPUT_FIG = "all_models_dipole_log.png"

# ============================================================
# Model definitions
# md_yes corresponds to elec_checkpoint_mae_test.dat
# ============================================================
COMPARISON_MODELS = [
    {
        "name": "q_double",
        "file": "q_double.dat",
        "title": r"$\mathcal{W}_{q}=54$, $\mathcal{W}_{d}=27$",
        "color": "darkred",
        "marker": "o",
        "linestyle": "-",
    },
    {
        "name": "no_q",
        "file": "no_q.dat",
        "title": r"$\mathcal{W}_{q}=1$, $\mathcal{W}_{d}=27$",
        "color": "royalblue",
        "marker": "s",
        "linestyle": "-",
    },
    {
        "name": "no_d",
        "file": "no_d.dat",
        "title": r"$\mathcal{W}_{q}=14$, $\mathcal{W}_{d}=0$",
        "color": "darkgreen",
        "marker": "^",
        "linestyle": "-",
    },
    {
        "name": "no_d_q",
        "file": "no_d_q.dat",
        "title": r"$\mathcal{W}_{q}=0$, $\mathcal{W}_{d}=0$",
        "color": "purple",
        "marker": "D",
        "linestyle": "-",
    },
    {
        "name": "md_yes",
        "file": "elec_checkpoint_mae_test.dat",
        "title": r"$\mathcal{W}_{q}=14$, $\mathcal{W}_{d}=27$",
        "color": "black",
        "marker": "v",
        "linestyle": "-",
    },
]

# ============================================================
# Column indices in checkpoint_mae_test-style files
# ============================================================
COL_STEP = 0
COL_DMAE = 14
COL_DRMSE = 15

# ============================================================
# Matplotlib global style
# ============================================================
plt.rcParams.update({
    "font.size": TICK_FONTSIZE,
    "axes.linewidth": SPINE_WIDTH,
    "xtick.major.width": TICK_WIDTH,
    "ytick.major.width": TICK_WIDTH,
    "xtick.minor.width": TICK_WIDTH,
    "ytick.minor.width": TICK_WIDTH,
    "xtick.major.size": MAJOR_TICK_LENGTH,
    "ytick.major.size": MAJOR_TICK_LENGTH,
    "xtick.minor.size": MINOR_TICK_LENGTH,
    "ytick.minor.size": MINOR_TICK_LENGTH,
})

# ============================================================
# Helper function
# ============================================================
def load_dipole_data(filepath):
    data = np.loadtxt(filepath, comments="#", dtype=str)

    steps = data[:, COL_STEP].astype(float)
    dmae = data[:, COL_DMAE].astype(float)
    drmse = data[:, COL_DRMSE].astype(float)

    mask = (
        (steps > 0) &
        (dmae > 0) &
        (drmse > 0)
    )

    return steps[mask], dmae[mask], drmse[mask]

# ============================================================
# Create figure
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharex=True)
ax1, ax2 = axes

plotted_any = False

for model in COMPARISON_MODELS:
    filepath = BASE_DIR / model["file"]

    if not filepath.is_file():
        print(f"WARNING: missing file, skipping: {filepath}")
        continue

    steps, dmae, drmse = load_dipole_data(filepath)
    plotted_any = True

    ax1.plot(
        steps, dmae,
        color=model["color"],
        marker=model["marker"],
        linestyle=model["linestyle"],
        linewidth=LINEWIDTH,
        markersize=MARKERSIZE,
        label=model["title"],
    )

    ax2.plot(
        steps, drmse,
        color=model["color"],
        marker=model["marker"],
        linestyle=model["linestyle"],
        linewidth=LINEWIDTH,
        markersize=MARKERSIZE,
        label=model["title"],
    )

if not plotted_any:
    raise RuntimeError("No valid input files were found.")

# ============================================================
# Axis scales and labels
# ============================================================
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlabel("Checkpoint step", fontsize=LABEL_FONTSIZE)
ax1.set_ylabel("Dipole MAE", fontsize=LABEL_FONTSIZE)
ax1.set_title("Dipole MAE", fontsize=TITLE_FONTSIZE)

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlabel("Checkpoint step", fontsize=LABEL_FONTSIZE)
ax2.set_ylabel("Dipole RMSE", fontsize=LABEL_FONTSIZE)
ax2.set_title("Dipole RMSE", fontsize=TITLE_FONTSIZE)

# ============================================================
# Panel labels
# ============================================================
ax1.text(
    0.04, 0.93, "A",
    transform=ax1.transAxes,
    fontsize=TITLE_FONTSIZE,
    fontweight="bold"
)

ax2.text(
    0.04, 0.93, "B",
    transform=ax2.transAxes,
    fontsize=TITLE_FONTSIZE,
    fontweight="bold"
)

# ============================================================
# Log formatting
# ============================================================
for ax in axes:
    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        labelsize=TICK_FONTSIZE
    )

    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)

# ============================================================
# Legend
# ============================================================
handles, labels = ax1.get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    ncol=5,
    frameon=False,
    fontsize=LEGEND_FONTSIZE,
)

plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.80])
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", OUTPUT_FIG)
