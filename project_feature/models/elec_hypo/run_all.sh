#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Run location
# ============================================================
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

PYTHON="${PYTHON:-python}"
EVALUATION_SCRIPT="predict_mae_signed.py"

# ============================================================
# Prevent each TensorFlow process from spawning many threads
# ============================================================
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# ============================================================
# Models to recalculate
#
# The standard elec model is not included because its result:
#   elec_checkpoint_mae_test.dat
# is already correct.
# ============================================================
MODELS=(
    "d_double"
    "no_d_q"
    "no_q"
    "no_d"
    "q_double"
)

# ============================================================
# Model-specific input files
# ============================================================
declare -A INPUT_FILES=(
    ["d_double"]="d_double_run_malonaldehyde_tl.inp"
    ["no_d_q"]="no_d_q_run_malonaldehyde_tl.inp"
    ["no_q"]="no_q_run_malonaldehyde_tl.inp"
    ["no_d"]="no_d_run_malonaldehyde_tl.inp"
    ["q_double"]="q_double_run_malonaldehyde_tl.inp"
)

# ============================================================
# CPU assignment
# ============================================================
declare -A CPU_IDS=(
    ["d_double"]="0"
    ["no_d_q"]="1"
    ["no_q"]="2"
    ["no_d"]="3"
    ["q_double"]="4"
)

# ============================================================
# Pre-run checks
# ============================================================
if [[ ! -f "$EVALUATION_SCRIPT" ]]; then
    echo "ERROR: evaluation script not found:"
    echo "  $BASE_DIR/$EVALUATION_SCRIPT"
    exit 1
fi

echo "Checking model directories and input files..."
echo

for model in "${MODELS[@]}"; do
    input_file="${INPUT_FILES[$model]}"

    if [[ ! -d "$model" ]]; then
        echo "ERROR: checkpoint directory is missing:"
        echo "  $BASE_DIR/$model"
        exit 1
    fi

    if [[ ! -f "$input_file" ]]; then
        echo "ERROR: input file is missing:"
        echo "  $BASE_DIR/$input_file"
        exit 1
    fi

    if ! grep -q -- "--use_electrostatic=1" "$input_file"; then
        echo "ERROR: the following input does not contain:"
        echo "  --use_electrostatic=1"
        echo
        echo "Input file:"
        echo "  $input_file"
        exit 1
    fi

    echo "OK: $model"
    echo "    input: $input_file"
done

echo
echo "All pre-run checks passed."
echo

# ============================================================
# Store process IDs
# ============================================================
declare -A PIDS

# ============================================================
# Stop child processes if the script is interrupted
# ============================================================
cleanup() {
    echo
    echo "Stopping active calculations..."

    for model in "${MODELS[@]}"; do
        if [[ -n "${PIDS[$model]:-}" ]]; then
            kill "${PIDS[$model]}" 2>/dev/null || true
        fi
    done
}

trap cleanup INT TERM

# ============================================================
# Launch all five calculations in parallel
# ============================================================
for model in "${MODELS[@]}"; do
    input_file="${INPUT_FILES[$model]}"
    cpu_id="${CPU_IDS[$model]}"

    output_file="${model}.dat"
    best_file="best_${model}.dat"
    log_file="${model}.log"

    echo "Starting $model"
    echo "    CPU        : $cpu_id"
    echo "    checkpoint : $model"
    echo "    input      : $input_file"
    echo "    output     : $output_file"
    echo "    best       : $best_file"
    echo "    log        : $log_file"
    echo

    taskset -c "$cpu_id" \
        "$PYTHON" "$EVALUATION_SCRIPT" "@${input_file}" \
        --checkpoint_dir "$model" \
        --ckpt_type elec \
        --outfile "$output_file" \
        --best_outfile "$best_file" \
        > "$log_file" 2>&1 &

    PIDS["$model"]=$!
done

echo "============================================================"
echo "Started calculations"
echo "============================================================"

for model in "${MODELS[@]}"; do
    printf "%-12s PID=%-8s CPU=%s\n" \
        "$model" \
        "${PIDS[$model]}" \
        "${CPU_IDS[$model]}"
done

echo "============================================================"
echo

# ============================================================
# Wait for all jobs and report their status
# ============================================================
failed_models=()

for model in "${MODELS[@]}"; do
    pid="${PIDS[$model]}"

    if wait "$pid"; then
        echo "FINISHED: $model"
    else
        exit_code=$?
        echo "FAILED:   $model, exit code=$exit_code"
        failed_models+=("$model")
    fi
done

trap - INT TERM

echo
echo "============================================================"

if (( ${#failed_models[@]} > 0 )); then
    echo "Some calculations failed:"
    printf "  %s\n" "${failed_models[@]}"

    echo
    echo "Check the corresponding log files:"
    for model in "${failed_models[@]}"; do
        echo "  ${model}.log"
    done

    exit 1
fi

echo "All five calculations finished successfully."
echo
echo "Generated result files:"

for model in "${MODELS[@]}"; do
    echo "  ${model}.dat"
    echo "  best_${model}.dat"
done

echo "============================================================"
