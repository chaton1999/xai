#!/usr/bin/env python3

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import (
    LogFormatterMathtext,
    LogLocator,
    NullFormatter,
)

# ============================================================
# General figure settings
# ============================================================
FIGSIZE = (20.0, 16.0)

TITLE_FONTSIZE = 34
LABEL_FONTSIZE = 32
TICK_FONTSIZE = 28
LEGEND_FONTSIZE = 20

LINEWIDTH = 3.5

SPINE_WIDTH = 2.2
MAJOR_TICK_LENGTH = 10
MINOR_TICK_LENGTH = 5
TICK_WIDTH = 2.0

# Nine models are shown, so three legend columns give
# three rows with three entries per row.
LEGEND_NCOL = 3

# ============================================================
# Figure layout settings
# ============================================================
LEFT_SPACE = 0.11
RIGHT_SPACE = 0.97
BOTTOM_SPACE = 0.09
TOP_SPACE = 0.70

WSPACE = 0.30
HSPACE = 0.22

# ============================================================
# Input and output paths
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

OUTPUT_FIG_MAE = BASE_DIR / "all_models_mae_2x2.png"
OUTPUT_FIG_RMSE = BASE_DIR / "all_models_rmse_2x2.png"

# ============================================================
# Line colors
# ============================================================
COLOR_Q_DOUBLE = "red"
COLOR_NOE_Q_DOUBLE = "lightsalmon"

COLOR_D_DOUBLE = "black"

COLOR_NO_Q = "royalblue"
COLOR_NO_D = "cyan"

COLOR_NO_D_Q = "deeppink"
COLOR_NOE_NO_D_Q = "violet"

COLOR_MD_YES = "green"
COLOR_MD_NO = "lawngreen"

# ============================================================
# Line styles
# ============================================================
LINESTYLE_Q_DOUBLE = "-"
LINESTYLE_NOE_Q_DOUBLE = "--"

LINESTYLE_D_DOUBLE = "-"

LINESTYLE_NO_Q = "-"
LINESTYLE_NO_D = "-"

LINESTYLE_NO_D_Q = "-"
LINESTYLE_NOE_NO_D_Q = "--"

LINESTYLE_MD_YES = "-"
LINESTYLE_MD_NO = "--"

# ============================================================
# Column definitions: new signed-file format
# ============================================================
#
#  0  step
#  1  checkpoint_path
#
#  2  EMAE_eV
#  3  EMAE_kcalmol
#  4  ERMSE_eV
#  5  ERMSE_kcalmol
#  6  EME_eV
#  7  EME_kcalmol
#
#  8  FMAE_eVA
#  9  FMAE_kcalmolA
# 10  FRMSE_eVA
# 11  FRMSE_kcalmolA
# 12  FME_eVA
# 13  FME_kcalmolA
#
# 14  DMAE
# 15  DRMSE
# 16  DME
#
# 17  QMAE
# 18  QRMSE
# 19  QME
#
# Energy is read directly in kcal/mol.
# Force is read directly in kcal/mol/Angstrom.
# ============================================================
SIGNED_COLUMNS = {
    "energy_mae": 3,
    "energy_rmse": 5,

    "force_mae": 9,
    "force_rmse": 11,

    "dipole_mae": 14,
    "dipole_rmse": 15,

    "charge_mae": 17,
    "charge_rmse": 18,
}

# ============================================================
# Column definitions: old t1 file format
# ============================================================
#
#  0  step
#  1  checkpoint_path
#
#  2  EMAE_eV
#  3  EMAE_kcalmol
#  4  ERMSE_eV
#  5  ERMSE_kcalmol
#
#  6  FMAE_eVA
#  7  FMAE_kcalmolA
#  8  FRMSE_eVA
#  9  FRMSE_kcalmolA
#
# 10  DMAE
# 11  DRMSE
#
# 12  QMAE
# 13  QRMSE
# ============================================================
OLD_T1_COLUMNS = {
    "energy_mae": 3,
    "energy_rmse": 5,

    "force_mae": 7,
    "force_rmse": 9,

    "dipole_mae": 10,
    "dipole_rmse": 11,

    "charge_mae": 12,
    "charge_rmse": 13,
}

# ============================================================
# Model definitions
# ============================================================
COMPARISON_MODELS = [
    # --------------------------------------------------------
    # E_elec=True, Wq=54, Wd=27
    # --------------------------------------------------------
    {
        "name": "q_double",
        "file": "q_double.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{True}$, "
            r"$\mathcal{W}_{q}=54$, "
            r"$\mathcal{W}_{d}=27$"
        ),
        "color": COLOR_Q_DOUBLE,
        "linestyle": LINESTYLE_Q_DOUBLE,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # E_elec=False, Wq=54, Wd=27
    # --------------------------------------------------------
    {
        "name": "noe_q_double",
        "file": "../no_elec_hypo/noe_q_double.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{False}$, "
            r"$\mathcal{W}_{q}=54$, "
            r"$\mathcal{W}_{d}=27$"
        ),
        "color": COLOR_NOE_Q_DOUBLE,
        "linestyle": LINESTYLE_NOE_Q_DOUBLE,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # E_elec=True, Wq=14, Wd=54
    # Double dipole-loss weight
    # --------------------------------------------------------
    {
        "name": "d_double",
        "file": "d_double.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{True}$, "
            r"$\mathcal{W}_{q}=14$, "
            r"$\mathcal{W}_{d}=54$"
        ),
        "color": COLOR_D_DOUBLE,
        "linestyle": LINESTYLE_D_DOUBLE,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # E_elec=True, Wq=1, Wd=27
    # --------------------------------------------------------
    {
        "name": "no_q",
        "file": "no_q.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{True}$, "
            r"$\mathcal{W}_{q}=1$, "
            r"$\mathcal{W}_{d}=27$"
        ),
        "color": COLOR_NO_Q,
        "linestyle": LINESTYLE_NO_Q,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # E_elec=True, Wq=14, Wd=0
    # --------------------------------------------------------
    {
        "name": "no_d",
        "file": "no_d.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{True}$, "
            r"$\mathcal{W}_{q}=14$, "
            r"$\mathcal{W}_{d}=0$"
        ),
        "color": COLOR_NO_D,
        "linestyle": LINESTYLE_NO_D,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # E_elec=True, Wq=0, Wd=0
    # --------------------------------------------------------
    {
        "name": "no_d_q",
        "file": "no_d_q.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{True}$, "
            r"$\mathcal{W}_{q}=0$, "
            r"$\mathcal{W}_{d}=0$"
        ),
        "color": COLOR_NO_D_Q,
        "linestyle": LINESTYLE_NO_D_Q,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # E_elec=False, Wq=0, Wd=0
    # --------------------------------------------------------
    {
        "name": "noe_no_d_q",
        "file": "../no_elec_hypo/noe_no_d_q.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{False}$, "
            r"$\mathcal{W}_{q}=0$, "
            r"$\mathcal{W}_{d}=0$"
        ),
        "color": COLOR_NOE_NO_D_Q,
        "linestyle": LINESTYLE_NOE_NO_D_Q,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # Standard E_elec=True model
    # Wq=14, Wd=27
    # --------------------------------------------------------
    {
        "name": "md_yes",
        "file": "elec_checkpoint_mae_test.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{True}$, "
            r"$\mathcal{W}_{q}=14$, "
            r"$\mathcal{W}_{d}=27$"
        ),
        "color": COLOR_MD_YES,
        "linestyle": LINESTYLE_MD_YES,
        "col_step": 0,
        "cols": SIGNED_COLUMNS,
    },

    # --------------------------------------------------------
    # Standard E_elec=False model
    # Wq=14, Wd=27
    # --------------------------------------------------------
    {
        "name": "md_no",
        "file": "../t1_checkpoint_mae_test.dat",
        "title": (
            r"$E_{\mathrm{elec}}=\mathrm{False}$, "
            r"$\mathcal{W}_{q}=14$, "
            r"$\mathcal{W}_{d}=27$"
        ),
        "color": COLOR_MD_NO,
        "linestyle": LINESTYLE_MD_NO,
        "col_step": 0,
        "cols": OLD_T1_COLUMNS,
    },
]

# ============================================================
# Matplotlib style
# ============================================================
plt.rcParams.update(
    {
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
    }
)

# Suppress the NumPy warning caused by empty/comment-only
# lines near the beginning of some input files.
warnings.filterwarnings(
    "ignore",
    message=r"Input line .* contained no data.*",
    category=UserWarning,
)

# ============================================================
# Load one metric
# ============================================================
def load_metric_data(
    filepath,
    col_step,
    col_metric,
):
    """
    Load checkpoint steps and one requested metric.

    Zero, negative, NaN and infinite values are removed because
    logarithmic axes cannot display them.
    """
    data = np.loadtxt(
        filepath,
        comments="#",
        dtype=str,
    )

    data = np.atleast_2d(data)

    required_column = max(
        col_step,
        col_metric,
    )

    if data.shape[1] <= required_column:
        raise ValueError(
            f"{filepath} contains {data.shape[1]} columns, "
            f"but column {required_column} was requested."
        )

    steps = data[:, col_step].astype(float)
    values = data[:, col_metric].astype(float)

    mask = (
        np.isfinite(steps)
        & np.isfinite(values)
        & (steps > 0)
        & (values > 0)
    )

    steps = steps[mask]
    values = values[mask]

    # Sort by checkpoint step
    sort_indices = np.argsort(steps)

    return (
        steps[sort_indices],
        values[sort_indices],
    )

# ============================================================
# Log-axis formatting
# ============================================================
def format_log_axis(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")

    # Major x ticks
    ax.xaxis.set_major_locator(
        LogLocator(base=10.0)
    )

    ax.xaxis.set_major_formatter(
        LogFormatterMathtext(base=10.0)
    )

    # Minor x ticks
    ax.xaxis.set_minor_locator(
        LogLocator(
            base=10.0,
            subs=np.arange(2, 10) * 0.1,
        )
    )

    ax.xaxis.set_minor_formatter(
        NullFormatter()
    )

    # Major y ticks
    ax.yaxis.set_major_locator(
        LogLocator(base=10.0)
    )

    ax.yaxis.set_major_formatter(
        LogFormatterMathtext(base=10.0)
    )

    # Minor y ticks
    ax.yaxis.set_minor_locator(
        LogLocator(
            base=10.0,
            subs=np.arange(2, 10) * 0.1,
        )
    )

    ax.yaxis.set_minor_formatter(
        NullFormatter()
    )

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        labelsize=TICK_FONTSIZE,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)

# ============================================================
# Plot one model on one panel
# ============================================================
def plot_model_metric(
    ax,
    model,
    metric_key,
):
    filepath = (
        BASE_DIR / model["file"]
    ).resolve()

    if not filepath.is_file():
        print(
            f"WARNING: missing file for "
            f"{model['name']}: {filepath}"
        )
        return False

    metric_column = model["cols"][metric_key]

    try:
        steps, values = load_metric_data(
            filepath=filepath,
            col_step=model["col_step"],
            col_metric=metric_column,
        )

    except Exception as error:
        print(
            f"WARNING: could not read "
            f"{model['name']} from {filepath}"
        )
        print(f"Reason: {error}")
        return False

    if len(steps) == 0:
        print(
            f"WARNING: no positive finite "
            f"{metric_key} values in {filepath}"
        )
        return False

    # Lines only: no markers or symbols
    ax.plot(
        steps,
        values,
        color=model["color"],
        linestyle=model["linestyle"],
        linewidth=LINEWIDTH,
        label=model["title"],
    )

    return True

# ============================================================
# Metric configuration
# ============================================================
def get_metric_configuration(metric_type):
    """
    Return metric columns, titles and labels for either
    MAE or RMSE.
    """
    metric_type = metric_type.lower().strip()

    if metric_type == "mae":

        metric_keys = {
            "energy": "energy_mae",
            "dipole": "dipole_mae",
            "force": "force_mae",
            "charge": "charge_mae",
        }

        panel_titles = {
            "energy": r"$E$ MAE",
            "dipole": r"$\mu$ MAE",
            "force": r"$F$ MAE",
            "charge": r"$Q$ MAE",
        }

        ylabels = {
            "energy": r"$E$ MAE (kcal/mol)",
            "dipole": r"$\mu$ MAE",
            "force": r"$F$ MAE (kcal/mol/$\AA$)",
            "charge": r"$Q$ MAE",
        }

    elif metric_type == "rmse":

        metric_keys = {
            "energy": "energy_rmse",
            "dipole": "dipole_rmse",
            "force": "force_rmse",
            "charge": "charge_rmse",
        }

        panel_titles = {
            "energy": r"$E$ RMSE",
            "dipole": r"$\mu$ RMSE",
            "force": r"$F$ RMSE",
            "charge": r"$Q$ RMSE",
        }

        ylabels = {
            "energy": r"$E$ RMSE (kcal/mol)",
            "dipole": r"$\mu$ RMSE",
            "force": r"$F$ RMSE (kcal/mol/$\AA$)",
            "charge": r"$Q$ RMSE",
        }

    else:
        raise ValueError(
            "metric_type must be 'mae' or 'rmse'."
        )

    return metric_keys, panel_titles, ylabels

# ============================================================
# Create one complete 2 x 2 figure
# ============================================================
def create_metric_figure(
    metric_type,
    output_file,
):
    metric_keys, panel_titles, ylabels = (
        get_metric_configuration(metric_type)
    )

    # --------------------------------------------------------
    # Create figure
    #
    # A: Energy
    # B: Dipole
    # C: Force
    # D: Charge
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=FIGSIZE,
        sharex=True,
    )

    ax_energy = axes[0, 0]
    ax_dipole = axes[0, 1]
    ax_force = axes[1, 0]
    ax_charge = axes[1, 1]

    panel_axes = {
        "energy": ax_energy,
        "dipole": ax_dipole,
        "force": ax_force,
        "charge": ax_charge,
    }

    # --------------------------------------------------------
    # Plot all models
    # --------------------------------------------------------
    plotted_any = False

    for model in COMPARISON_MODELS:

        model_plotted = False

        for quantity, ax in panel_axes.items():

            success = plot_model_metric(
                ax=ax,
                model=model,
                metric_key=metric_keys[quantity],
            )

            if success:
                model_plotted = True

        if model_plotted:
            plotted_any = True

    if not plotted_any:
        plt.close(fig)

        raise RuntimeError(
            f"No valid data could be plotted for "
            f"{metric_type.upper()}."
        )

    # --------------------------------------------------------
    # Panel titles and y-axis labels
    # --------------------------------------------------------
    for quantity, ax in panel_axes.items():

        ax.set_title(
            panel_titles[quantity],
            fontsize=TITLE_FONTSIZE,
        )

        ax.set_ylabel(
            ylabels[quantity],
            fontsize=LABEL_FONTSIZE,
        )

    # --------------------------------------------------------
    # Bottom-row x-axis labels
    # --------------------------------------------------------
    ax_force.set_xlabel(
        "Checkpoint step",
        fontsize=LABEL_FONTSIZE,
    )

    ax_charge.set_xlabel(
        "Checkpoint step",
        fontsize=LABEL_FONTSIZE,
    )

    # Remove top-row x tick labels
    ax_energy.tick_params(
        axis="x",
        which="both",
        labelbottom=False,
    )

    ax_dipole.tick_params(
        axis="x",
        which="both",
        labelbottom=False,
    )

    # --------------------------------------------------------
    # Panel labels
    # --------------------------------------------------------
    panel_labels = {
        ax_energy: "A",
        ax_dipole: "B",
        ax_force: "C",
        ax_charge: "D",
    }

    for ax, panel_label in panel_labels.items():

        ax.text(
            0.04,
            0.92,
            panel_label,
            transform=ax.transAxes,
            fontsize=TITLE_FONTSIZE,
            fontweight="bold",
            horizontalalignment="left",
            verticalalignment="top",
        )

    # --------------------------------------------------------
    # Log formatting
    # --------------------------------------------------------
    for ax in axes.flat:
        format_log_axis(ax)

    # --------------------------------------------------------
    # Shared figure legend
    # --------------------------------------------------------
    handles, labels = (
        ax_energy.get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=LEGEND_NCOL,
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        handlelength=3.5,
        columnspacing=1.6,
        handletextpad=0.7,
    )

    # --------------------------------------------------------
    # Figure spacing
    # --------------------------------------------------------
    fig.subplots_adjust(
        left=LEFT_SPACE,
        right=RIGHT_SPACE,
        bottom=BOTTOM_SPACE,
        top=TOP_SPACE,
        wspace=WSPACE,
        hspace=HSPACE,
    )

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------
    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    print(
        f"Saved {metric_type.upper()} figure: "
        f"{output_file}"
    )

    return fig

# ============================================================
# Main program
# ============================================================
def main():
    # Create Figure 1: MAE
    create_metric_figure(
        metric_type="mae",
        output_file=OUTPUT_FIG_MAE,
    )

    # Create Figure 2: RMSE
    create_metric_figure(
        metric_type="rmse",
        output_file=OUTPUT_FIG_RMSE,
    )

    # Display both figures
    plt.show()


if __name__ == "__main__":
    main()
