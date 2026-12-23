#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


# ============================================================
# Input / output
# ============================================================
INPUT_FILE = "checkpoint_mae_test.dat"
OUTPUT_FIG = "checkpoint_dipole.png"


# ============================================================
# Plot settings
# ============================================================
FONT_SIZE = 24
LINE_WIDTH = 3.0
MARKER_SIZE = 5

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "axes.linewidth": 3.0,
    "xtick.major.width": 3.0,
    "ytick.major.width": 3.0,
    "xtick.minor.width": 2.0,
    "ytick.minor.width": 2.0,
    "xtick.major.size": 8,
    "ytick.major.size": 8,
    "xtick.minor.size": 5,
    "ytick.minor.size": 5,
})


# ============================================================
# Load data
# ============================================================
data = np.loadtxt(INPUT_FILE, comments="#", dtype=str)

steps = data[:, 0].astype(float)

DMAE = data[:, 10].astype(float)
DRMSE = data[:, 11].astype(float)


# ============================================================
# Remove invalid values
# ============================================================
mask = (
    (steps > 0) &
    (DMAE > 0) &
    (DRMSE > 0)
)

steps = steps[mask]
DMAE = DMAE[mask]
DRMSE = DRMSE[mask]


# ============================================================
# Plot
# ============================================================
fig, ax = plt.subplots(figsize=(9, 7))

ax.plot(
    steps,
    DMAE,
    marker="o",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    label="Dipole MAE"
)

ax.plot(
    steps,
    DRMSE,
    marker="s",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    label="Dipole RMSE"
)

# Keep checkpoint axis logarithmic
ax.set_xscale("log")

# Keep dipole axis normal, not log
ax.set_yscale("linear")

ax.set_xlabel("Checkpoint step")
ax.set_ylabel("Dipole error")

ax.legend(
    frameon=False,
    fontsize=18
)

# ============================================================
# Remove scientific notation from y-axis
# ============================================================
formatter = ScalarFormatter(useMathText=False)
formatter.set_scientific(False)
formatter.set_useOffset(False)

ax.yaxis.set_major_formatter(formatter)

ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True
)

plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", OUTPUT_FIG)
