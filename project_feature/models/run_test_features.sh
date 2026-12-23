#!/usr/bin/env bash
# Extract every checkpoint of ONE model, or one requested checkpoint.
# Requires Bash 4+, the legacy PhysNet environment, and the existing model code.
set -uo pipefail

usage() {
    cat <<'HELP'
Usage: bash run_test_features.sh MODEL [all|STEP] [--prepare-only|--check-only]

Models: md_yes md_no q_double d_double no_q no_d no_d_q
        noe_q_double noe_no_d_q vinyl

Examples:
  bash run_test_features.sh md_yes
  bash run_test_features.sh vinyl 1000000

Environment overrides:
  PYTHON=python                 Python executable from your legacy PhysNet env
  MODELS_ROOT=<script folder>    Folder containing models, inputs, training/ and calculator
  ANALYSIS_ROOT=<parent>/test_set_analysis
  OVERWRITE=0                   1 recomputes checkpoint NPZs; 0 skips existing NPZs
  SAVE_FLOAT64=0                1 stores features in float64 (does not change network precision)
  THREADS_PER_MODEL=1            Threads used per checkpoint process
  CUDA_VISIBLE_DEVICES=-1        CPU by default; override to use a GPU

--check-only checks paths and discovers complete checkpoints, without executing Python.
--prepare-only also creates/validates shared references, without evaluating checkpoints.
HELP
}

if [[ $# -eq 0 || ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    [[ $# -gt 0 ]] && exit 0 || exit 2
fi

MODEL="$1"
shift
STEP=all
ACTION=run
step_seen=0
for argument in "$@"; do
    case "$argument" in
        --prepare-only) ACTION=prepare ;;
        --check-only) ACTION=check ;;
        all|[0-9]*)
            if [[ $step_seen -eq 1 || ! $argument =~ ^(all|[0-9]+)$ ]]; then
                echo "ERROR: specify all or a single numeric checkpoint step." >&2
                exit 2
            fi
            STEP="$argument"
            step_seen=1
            ;;
        *) echo "ERROR: unknown argument: $argument" >&2; exit 2 ;;
    esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODELS_ROOT="${MODELS_ROOT:-$SCRIPT_DIR}"
if [[ ! -d "$MODELS_ROOT" ]]; then
    echo "ERROR: models directory does not exist: $MODELS_ROOT" >&2
    exit 1
fi
MODELS_ROOT="$(cd -- "$MODELS_ROOT" && pwd)"
ANALYSIS_ROOT="${ANALYSIS_ROOT:-$(dirname -- "$MODELS_ROOT")/test_set_analysis}"
PYTHON="${PYTHON:-python}"
EXTRACT_SCRIPT="$SCRIPT_DIR/extract_test_features.py"
OVERWRITE="${OVERWRITE:-0}"
SAVE_FLOAT64="${SAVE_FLOAT64:-0}"
THREADS_PER_MODEL="${THREADS_PER_MODEL:-1}"

if [[ ! $OVERWRITE =~ ^[01]$ || ! $SAVE_FLOAT64 =~ ^[01]$ || ! $THREADS_PER_MODEL =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: OVERWRITE/SAVE_FLOAT64 must be 0 or 1; THREADS_PER_MODEL must be positive." >&2
    exit 2
fi

TEST_GROUP=malonaldehyde
case "$MODEL" in
    md_yes) CHECKPOINT_DIR=elec; INPUT_FILE=elec_malonaldehyde_tl.inp ;;
    md_no) CHECKPOINT_DIR=t1; INPUT_FILE=t1_run_malonaldehyde_tl.inp ;;
    q_double|d_double|no_q|no_d|no_d_q)
        CHECKPOINT_DIR="elec_hypo/$MODEL"
        INPUT_FILE="elec_hypo/${MODEL}_run_malonaldehyde_tl.inp"
        ;;
    noe_q_double|noe_no_d_q)
        CHECKPOINT_DIR="no_elec_hypo/$MODEL"
        INPUT_FILE="no_elec_hypo/${MODEL}_run_malonaldehyde_tl.inp"
        ;;
    vinyl)
        CHECKPOINT_DIR=vinyl
        INPUT_FILE=run_acetaldehyde_tl.inp
        TEST_GROUP=vinyl
        ;;
    *) echo "ERROR: unknown model: $MODEL" >&2; usage >&2; exit 2 ;;
esac
CHECKPOINT_DIR="$MODELS_ROOT/$CHECKPOINT_DIR"
INPUT_FILE="$MODELS_ROOT/$INPUT_FILE"

for required_file in "$EXTRACT_SCRIPT" "$INPUT_FILE" \
    "$MODELS_ROOT/training/DataContainer.py" "$MODELS_ROOT/training/DataProvider.py" \
    "$MODELS_ROOT/NNCalculator_energy_module_out/NNCalculator.py"; do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: required file missing: $required_file" >&2
        exit 1
    fi
done
if [[ ! -d "$CHECKPOINT_DIR" ]]; then
    echo "ERROR: checkpoint directory missing: $CHECKPOINT_DIR" >&2
    exit 1
fi

# Use only matching index/data pairs. No .meta files are needed.
steps=()
for index_file in "$CHECKPOINT_DIR"/model.ckpt-*.index; do
    [[ -f "$index_file" ]] || continue
    filename="${index_file##*/}"
    if [[ $filename =~ ^model\.ckpt-([0-9]+)\.index$ ]]; then
        step="${BASH_REMATCH[1]}"
        [[ $STEP == all || $step == "$STEP" ]] || continue
        if [[ -f "${index_file%.index}.data-00000-of-00001" ]]; then
            steps+=("$step")
        else
            echo "Skipping incomplete checkpoint: ${index_file%.index}" >&2
        fi
    fi
done
if [[ ${#steps[@]} -eq 0 ]]; then
    echo "ERROR: no complete checkpoints for $MODEL (selection: $STEP)." >&2
    exit 1
fi
mapfile -t steps < <(printf '%s\n' "${steps[@]}" | sort -n -u)
echo "MODEL=$MODEL GROUP=$TEST_GROUP COMPLETE_CHECKPOINTS=${#steps[@]}"
echo "Input: $INPUT_FILE"
echo "Checkpoints: $CHECKPOINT_DIR"
[[ $ACTION == check ]] && exit 0

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "ERROR: Python executable not found: $PYTHON" >&2
    exit 1
fi

# Resolve relative dataset paths against models/, as in your original workflow.
cd -- "$MODELS_ROOT" || exit 1
mkdir -p -- "$ANALYSIS_ROOT" || exit 1
ANALYSIS_ROOT="$(cd -- "$ANALYSIS_ROOT" && pwd)"
TEST_SET_DIR="$ANALYSIS_ROOT/test_set/$TEST_GROUP"
FEATURE_DIR="$ANALYSIS_ROOT/features/$MODEL"
LOG_DIR="$ANALYSIS_ROOT/logs/$MODEL"
mkdir -p -- "$TEST_SET_DIR" "$FEATURE_DIR" "$LOG_DIR" || exit 1

export PYTHONPATH="$MODELS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$THREADS_PER_MODEL"
export MKL_NUM_THREADS="$THREADS_PER_MODEL"
export OPENBLAS_NUM_THREADS="$THREADS_PER_MODEL"
export NUMEXPR_NUM_THREADS="$THREADS_PER_MODEL"
export TF_NUM_INTRAOP_THREADS="$THREADS_PER_MODEL"
export TF_NUM_INTEROP_THREADS="$THREADS_PER_MODEL"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:--1}"

active_pid=""
stop_child() {
    local signal_status="$1"
    if [[ -n "$active_pid" ]]; then
        kill "$active_pid" 2>/dev/null || true
        wait "$active_pid" 2>/dev/null || true
    fi
    exit "$signal_status"
}
trap 'stop_child 130' INT
trap 'stop_child 143' TERM
run_python() {
    "$PYTHON" "$@" &
    active_pid=$!
    local result=0
    wait "$active_pid" || result=$?
    active_pid=""
    return "$result"
}

shared_args=(
    "@$INPUT_FILE" --model_name "$MODEL"
    --test_set_npz "$TEST_SET_DIR/test_set_reference.npz"
    --test_set_traj "$TEST_SET_DIR/test_set.traj"
)

# Every variant must reproduce exactly the same shared reference arrays.
if ! run_python "$EXTRACT_SCRIPT" "${shared_args[@]}" --validate_test_only \
    > "$LOG_DIR/prepare.log" 2>&1; then
    echo "ERROR: test-set preparation/validation failed: $LOG_DIR/prepare.log" >&2
    tail -n 12 "$LOG_DIR/prepare.log" >&2
    exit 1
fi
echo "Validated references: $TEST_SET_DIR"
[[ $ACTION == prepare ]] && exit 0

extra_args=()
[[ $OVERWRITE == 1 ]] && extra_args+=(--overwrite)
[[ $SAVE_FLOAT64 == 1 ]] && extra_args+=(--float64)
status_file="$FEATURE_DIR/extraction_status.tsv"
printf 'step\tstatus\toutput\tlog\n' > "$status_file"
completed=0
skipped=0
failed=0
for step in "${steps[@]}"; do
    checkpoint="$CHECKPOINT_DIR/model.ckpt-$step"
    output="$FEATURE_DIR/ckpt_$step.npz"
    log_file="$LOG_DIR/ckpt_$step.log"
    if [[ -f "$output" && $OVERWRITE == 0 ]]; then
        printf '%s\tSKIPPED_EXISTING\t%s\t%s\n' "$step" "$output" "$log_file" >> "$status_file"
        skipped=$((skipped + 1))
        echo "[$MODEL] step $step: existing output; skipped"
        continue
    fi
    echo "[$MODEL] step $step: extracting"
    if run_python "$EXTRACT_SCRIPT" "${shared_args[@]}" \
        --checkpoint "$checkpoint" --output "$output" "${extra_args[@]}" \
        > "$log_file" 2>&1 && [[ -s "$output" ]]; then
        completed=$((completed + 1))
        printf '%s\tOK\t%s\t%s\n' "$step" "$output" "$log_file" >> "$status_file"
    else
        failed=$((failed + 1))
        printf '%s\tFAILED\t%s\t%s\n' "$step" "$output" "$log_file" >> "$status_file"
        echo "[$MODEL] step $step FAILED; see $log_file" >&2
    fi
done
echo "[$MODEL] completed=$completed skipped=$skipped failed=$failed"
echo "Features: $FEATURE_DIR"
echo "Status: $status_file"
[[ $failed -eq 0 ]]
