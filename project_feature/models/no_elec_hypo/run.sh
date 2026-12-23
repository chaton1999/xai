#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Prevent each TensorFlow process from using many CPU threads
# ============================================================
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

PYTHON_SCRIPT="predict_mae_signed.py"
INPUT_FILE_2="noe_q_double_run_malonaldehyde_tl.inp"
INPUT_FILE_1="noe_no_d_q_run_malonaldehyde_tl.inp"


# ============================================================
# Run noe_no_d_q on CPU core 0
# ============================================================
taskset -c 0 python "${PYTHON_SCRIPT}" @"${INPUT_FILE_1}" \
    --checkpoint_dir noe_no_d_q \
    --ckpt_type noelec \
    --outfile noe_no_d_q.dat \
    --best_outfile best_noe_no_d_q.dat \
    > noe_no_d_q.log 2>&1 &

pid1=$!

# ============================================================
# Run noe_q_double on CPU core 1
# ============================================================
taskset -c 1 python "${PYTHON_SCRIPT}" @"${INPUT_FILE_2}" \
    --checkpoint_dir noe_q_double \
    --ckpt_type noelec \
    --outfile noe_q_double.dat \
    --best_outfile best_noe_q_double.dat \
    > noe_q_double.log 2>&1 &

pid2=$!

echo "Started:"
echo "noe_no_d_q   PID=${pid1} CPU=0"
echo "noe_q_double PID=${pid2} CPU=1"
echo

wait "${pid1}" "${pid2}"

echo
echo "Both calculations finished."
echo "Outputs:"
echo "  noe_no_d_q.dat"
echo "  best_noe_no_d_q.dat"
echo "  noe_q_double.dat"
echo "  best_noe_q_double.dat"
echo
echo "Logs:"
echo "  noe_no_d_q.log"
echo "  noe_q_double.log"
