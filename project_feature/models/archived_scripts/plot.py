#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter


# ============================================================
# Input / output
# ============================================================
INPUT_FILE = "checkpoint_mae_test.dat"
OUTPUT_FIG = "checkpoint_energy_dipole_log.png"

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

EMAE_kcal = data[:, 3].astype(float)
ERMSE_kcal = data[:, 5].astype(float)

DMAE = data[:, 10].astype(float)
DRMSE = data[:, 11].astype(float)


# ============================================================
# Remove zeros or negative values before log plotting
# ============================================================
mask = (
    (steps > 0) &
    (EMAE_kcal > 0) &
    (ERMSE_kcal > 0) &
    (DMAE > 0) &
    (DRMSE > 0)
)

steps = steps[mask]
EMAE_kcal = EMAE_kcal[mask]
ERMSE_kcal = ERMSE_kcal[mask]
DMAE = DMAE[mask]
DRMSE = DRMSE[mask]


# ============================================================
# Plot
# ============================================================
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 7),
    sharex=True
)

ax1, ax2 = axes


# ============================================================
# Panel A: Energy
# ============================================================
ax1.plot(
    steps,
    EMAE_kcal,
    marker="o",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    label="Energy MAE"
)

ax1.plot(
    steps,
    ERMSE_kcal,
    marker="s",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    label="Energy RMSE"
)

ax1.set_xscale("log")
ax1.set_yscale("log")

ax1.set_xlabel("Checkpoint step")
ax1.set_ylabel("Energy error (kcal/mol)")

ax1.legend(
    frameon=False,
    fontsize=18
)

ax1.text(
    0.04, 0.92,
    "A",
    transform=ax1.transAxes,
    fontsize=28,
    fontweight="bold"
)


# ============================================================
# Panel B: Dipole
# ============================================================
ax2.plot(
    steps,
    DMAE,
    marker="o",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    label="Dipole MAE"
)

ax2.plot(
    steps,
    DRMSE,
    marker="s",
    markersize=MARKER_SIZE,
    linewidth=LINE_WIDTH,
    label="Dipole RMSE"
)

ax2.set_xscale("log")
ax2.set_yscale("log")

ax2.set_xlabel("Checkpoint step")
ax2.set_ylabel("Dipole error")

ax2.legend(
    frameon=False,
    fontsize=18
)

ax2.text(
    0.04, 0.92,
    "B",
    transform=ax2.transAxes,
    fontsize=28,
    fontweight="bold"
)


# ============================================================
# Format log axes as 10^n
# ============================================================
for ax in axes:
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)


plt.tight_layout()
plt.savefig(OUTPUT_FIG, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", OUTPUT_FIG)
