#!/usr/bin/env bash

set -uo pipefail

# ============================================================
# PATHS
# ============================================================

BASE="/home/chaton/project_feature/models"

MODEL_NAME="vinyl"
MODEL_DIR="$BASE/$MODEL_NAME"

EXTRACT_SCRIPT="$BASE/extract_test_features.py"
INPUT_FILE="$BASE/run_acetaldehyde_tl.inp"

ANALYSIS_ROOT="/home/chaton/project_feature/model/vinyl/test_set_analysis"

TEST_SET_NPZ="$ANALYSIS_ROOT/test_set/test_set_reference.npz"
TEST_SET_TRAJ="$ANALYSIS_ROOT/test_set/test_set.traj"

OUTPUT_DIR="$ANALYSIS_ROOT/checkpoints"
LOG_DIR="$ANALYSIS_ROOT/logs"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# ============================================================
# SETTINGS
# ============================================================

# 1 = skip checkpoint if output NPZ already exists
# 0 = recompute everything
SKIP_DONE=1

# Keep each checkpoint evaluation on one CPU thread
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# ============================================================
# ACTIVATE PHYSNET ENVIRONMENT
# ============================================================

if command -v conda >/dev/null 2>&1; then

    eval "$(conda shell.bash hook)"
    conda activate env-physnet

else

    echo "ERROR: conda not found."
    exit 1

fi

echo ""
echo "Using Python:"
which python
echo ""

# ============================================================
# CHECK REQUIRED FILES
# ============================================================

if [[ ! -f "$EXTRACT_SCRIPT" ]]; then
    echo "ERROR: missing extract script:"
    echo "$EXTRACT_SCRIPT"
    exit 1
fi

if [[ ! -f "$INPUT_FILE" ]]; then
    echo "ERROR: missing PhysNet input file:"
    echo "$INPUT_FILE"
    exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: model directory missing:"
    echo "$MODEL_DIR"
    exit 1
fi

if [[ ! -f "$TEST_SET_NPZ" ]]; then
    echo "ERROR: test-set NPZ missing:"
    echo "$TEST_SET_NPZ"
    exit 1
fi

if [[ ! -f "$TEST_SET_TRAJ" ]]; then
    echo "ERROR: test-set trajectory missing:"
    echo "$TEST_SET_TRAJ"
    exit 1
fi

# ============================================================
# BUILD LIST OF COMPLETE CHECKPOINTS
# ============================================================

CKPT_LIST="$ANALYSIS_ROOT/checkpoints.list"

: > "$CKPT_LIST"

for index_file in "$MODEL_DIR"/model.ckpt-*.index; do

    [[ -e "$index_file" ]] || continue

    checkpoint="${index_file%.index}"
    data_file="${checkpoint}.data-00000-of-00001"

    # Only include complete TensorFlow checkpoints
    if [[ -f "$data_file" ]]; then
        echo "$checkpoint" >> "$CKPT_LIST"
    fi

done

sort -V "$CKPT_LIST" -o "$CKPT_LIST"

NCKPT=$(wc -l < "$CKPT_LIST")

echo "============================================================"
echo "PhysNet test-set extraction"
echo "============================================================"
echo "Model                : $MODEL_NAME"
echo "Complete checkpoints : $NCKPT"
echo "Execution            : SERIAL"
echo "Checkpoints at once  : 1"
echo ""
echo "Model directory:"
echo "  $MODEL_DIR"
echo ""
echo "Output directory:"
echo "  $OUTPUT_DIR"
echo ""
echo "Fixed test set:"
echo "  $TEST_SET_NPZ"
echo "============================================================"
echo ""

if [[ "$NCKPT" -eq 0 ]]; then
    echo "No complete checkpoints found."
    exit 0
fi

# ============================================================
# STATUS FILES
# ============================================================

STATUS_SUMMARY="$ANALYSIS_ROOT/test_extraction_status.dat"
FAILED_LIST="$ANALYSIS_ROOT/failed_checkpoints.list"

echo "# checkpoint status output_file" > "$STATUS_SUMMARY"
: > "$FAILED_LIST"

# ============================================================
# MAIN SERIAL LOOP
# ============================================================

COUNTER=0
N_OK=0
N_SKIP=0
N_FAILED=0

while IFS= read -r checkpoint; do

    COUNTER=$((COUNTER + 1))

    ckpt_name="$(basename "$checkpoint")"
    ckpt_num="${ckpt_name#model.ckpt-}"

    output_file="$OUTPUT_DIR/${ckpt_name}.npz"
    log_file="$LOG_DIR/${ckpt_name}.log"

    echo ""
    echo "============================================================"
    echo "[$COUNTER/$NCKPT] $ckpt_name"
    echo "Checkpoint:"
    echo "  $checkpoint"
    echo "============================================================"

    # --------------------------------------------------------
    # Skip already completed checkpoint
    # --------------------------------------------------------

    if [[ "$SKIP_DONE" -eq 1 && -f "$output_file" ]]; then

        echo "Already completed -- skipping"

        echo \
            "$ckpt_num OK_ALREADY_DONE $output_file" \
            >> "$STATUS_SUMMARY"

        N_SKIP=$((N_SKIP + 1))

        continue
    fi

    # --------------------------------------------------------
    # Run extraction
    # --------------------------------------------------------

    echo "Running test-set extraction..."

    if python "$EXTRACT_SCRIPT" \
        @"$INPUT_FILE" \
        --model_name "$MODEL_NAME" \
        --checkpoint "$checkpoint" \
        --output "$output_file" \
        --test_set_npz "$TEST_SET_NPZ" \
        --test_set_traj "$TEST_SET_TRAJ" \
        --overwrite \
        > "$log_file" 2>&1
    then

        if [[ -f "$output_file" ]]; then

            echo "Finished successfully."

            echo \
                "$ckpt_num OK $output_file" \
                >> "$STATUS_SUMMARY"

            N_OK=$((N_OK + 1))

        else

            echo "FAILED: Python finished but NPZ was not produced."

            echo \
                "$ckpt_num NO_OUTPUT $output_file" \
                >> "$STATUS_SUMMARY"

            echo \
                "$ckpt_name NO_OUTPUT" \
                >> "$FAILED_LIST"

            N_FAILED=$((N_FAILED + 1))

        fi

    else

        echo "FAILED."
        echo "See:"
        echo "  $log_file"

        echo \
            "$ckpt_num FAILED $output_file" \
            >> "$STATUS_SUMMARY"

        echo \
            "$ckpt_name FAILED" \
            >> "$FAILED_LIST"

        N_FAILED=$((N_FAILED + 1))

    fi

done < "$CKPT_LIST"

# ============================================================
# FINAL COUNTS
# ============================================================

N_OUTPUT=$(find "$OUTPUT_DIR" \
    -maxdepth 1 \
    -type f \
    -name "model.ckpt-*.npz" \
    | wc -l)

echo ""
echo "============================================================"
echo "ALL CHECKPOINTS FINISHED"
echo "============================================================"
echo "Complete checkpoints : $NCKPT"
echo "Calculated this run  : $N_OK"
echo "Already completed    : $N_SKIP"
echo "Failed               : $N_FAILED"
echo "NPZ files present    : $N_OUTPUT"
echo ""
echo "Status file:"
echo "  $STATUS_SUMMARY"
echo ""
echo "Failed checkpoints:"
echo "  $FAILED_LIST"
echo ""
echo "Output directory:"
echo "  $OUTPUT_DIR"
echo "============================================================"
