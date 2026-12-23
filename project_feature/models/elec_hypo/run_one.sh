#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Settings
# ============================================================
MODEL="d_double"
CPU_CORE=0
CKPT_TYPE="elec"

PYTHON_SCRIPT="predict_mae_signed.py"
INPUT_FILE="run_malonaldehyde_tl.inp"

OUTFILE="${MODEL}.dat"
BEST_OUTFILE="best_${MODEL}.dat"
LOGFILE="${MODEL}.log"

# ============================================================
# Prevent TensorFlow from spawning many CPU threads
# ============================================================
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# ============================================================
# Run one calculation
# ============================================================
echo "Starting calculation:"
echo "Model    : ${MODEL}"
echo "CPU core : ${CPU_CORE}"
echo "Output   : ${OUTFILE}"
echo "Log      : ${LOGFILE}"
echo

taskset -c "${CPU_CORE}" python "${PYTHON_SCRIPT}" @"${INPUT_FILE}" \
    --checkpoint_dir "${MODEL}" \
    --ckpt_type "${CKPT_TYPE}" \
    --outfile "${OUTFILE}" \
    --best_outfile "${BEST_OUTFILE}" \
    > "${LOGFILE}" 2>&1

echo
echo "Calculation finished."
echo "Results      : ${OUTFILE}"
echo "Best results : ${BEST_OUTFILE}"
echo "Log file     : ${LOGFILE}"
