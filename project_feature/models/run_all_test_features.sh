#!/usr/bin/env bash
# Run multiple models; checkpoints remain sequential within each model.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SINGLE_SCRIPT="$SCRIPT_DIR/run_test_features.sh"
MAX_JOBS="${MAX_JOBS:-2}"
DEFAULT_MODELS=(md_yes md_no q_double d_double no_q no_d no_d_q noe_q_double noe_no_d_q vinyl)

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'HELP'
Usage: bash run_all_test_features.sh [MODEL ...]

No arguments: run all nine malonaldehyde variants AND vinyl.
Examples:
  bash run_all_test_features.sh
  MAX_JOBS=3 bash run_all_test_features.sh md_yes md_no vinyl

MAX_JOBS defaults to 2 simultaneous models. Each model uses one CPU thread
unless THREADS_PER_MODEL is set. Checkpoints run sequentially per model.
Uses run_test_features.sh and its environment overrides.
Stop existing single-model runs of the same models before launching this script.
HELP
    exit 0
fi
if [[ ! $MAX_JOBS =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MAX_JOBS must be a positive integer." >&2
    exit 2
fi
if [[ ! -f "$SINGLE_SCRIPT" ]]; then
    echo "ERROR: missing $SINGLE_SCRIPT" >&2
    exit 1
fi
if [[ $# -gt 0 ]]; then
    models=("$@")
else
    models=("${DEFAULT_MODELS[@]}")
fi
declare -A seen
for model in "${models[@]}"; do
    if [[ -n ${seen[$model]:-} ]]; then
        echo "ERROR: duplicate model: $model" >&2
        exit 2
    fi
    seen[$model]=1
    # Check every selection before creating references or launching any model.
    bash "$SINGLE_SCRIPT" "$model" --check-only || exit 1
done

# Prepare/validate serially to avoid concurrent creation of shared reference files.
# All nine MA variants must match; vinyl is assigned a separate reference group.
for model in "${models[@]}"; do
    bash "$SINGLE_SCRIPT" "$model" --prepare-only || exit 1
done

pids=()
names=()
failed_models=()
stop_workers() {
    local signal_status="$1"
    local pid
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
    exit "$signal_status"
}
trap 'stop_workers 130' INT
trap 'stop_workers 143' TERM

wait_first() {
    if wait "${pids[0]}"; then
        echo "FINISHED MODEL: ${names[0]}"
    else
        echo "FAILED MODEL: ${names[0]}" >&2
        failed_models+=("${names[0]}")
    fi
    pids=("${pids[@]:1}")
    names=("${names[@]:1}")
}

echo "Launching ${#models[@]} models with MAX_JOBS=$MAX_JOBS"
for model in "${models[@]}"; do
    bash "$SINGLE_SCRIPT" "$model" &
    pids+=("$!")
    names+=("$model")
    if [[ ${#pids[@]} -ge $MAX_JOBS ]]; then
        wait_first
    fi
done
while [[ ${#pids[@]} -gt 0 ]]; do
    wait_first
done
trap - INT TERM

if [[ ${#failed_models[@]} -gt 0 ]]; then
    printf 'Failed model: %s\n' "${failed_models[@]}" >&2
    exit 1
fi
echo "All selected models completed. Outputs: <ANALYSIS_ROOT>/features/<model>/ckpt_<step>.npz"
