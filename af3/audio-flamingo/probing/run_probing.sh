#!/usr/bin/env bash
# AF3 layer-wise probing pipeline.
#
# Three stages, run sequentially:
#   1) Forward pass + dump per-layer activation tensors to disk.
#   2) Build per-task probe caches from those tensors.
#   3) Train MLP probes on the caches; results saved as JSON.
#
# Usage:
#   bash probing/run_probing.sh <model_path> <data_json> [probe_root]
#
# Arguments:
#   model_path   AF3 checkpoint (local dir or HF id).
#   data_json    Dataset JSON in the public schema (id, audio_path,
#                question, choice_a..d). The records must additionally carry a
#                `task_name` field; one probe is trained per task plus 'all'.
#   probe_root   Output root (default: probing_output_vp).
#
# Optional env-var overrides:
#   CUDA_VISIBLE_DEVICES   GPU(s) for stage 1 / stage 3 (default: 0)
#   STAGE1_PARALLEL_GPUS   Comma list of GPUs to parallelize stage 1 across
#                          (default: only $CUDA_VISIBLE_DEVICES).
#   EXPOSE_LAYERS          PCLM encoder layers if the checkpoint uses PCLM
#                          (default: "5,15,25,30"; leave empty for base AF3)
#   USE_SOUND_PCLM         true/false (default: true for PCLM checkpoints)
#   PROBE_LAYERS           MLP depth for the probe (default: 5)
#   PROBE_RESULTS_DIRNAME  Subdirectory under probe_root (default: probe_results_5layer)

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <model_path> <data_json> [probe_root]" >&2
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

MODEL_PATH=$1
DATA_JSON=$2
PROBE_ROOT=${3:-probing_output_vp}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
EXPOSE_LAYERS=${EXPOSE_LAYERS:-"5,15,25,30"}
USE_SOUND_PCLM=${USE_SOUND_PCLM:-true}
PCLM_EXCLUDE_FINAL=${PCLM_EXCLUDE_FINAL:-false}
PROBE_LAYERS=${PROBE_LAYERS:-5}
PROBE_RESULTS_DIRNAME=${PROBE_RESULTS_DIRNAME:-"probe_results_${PROBE_LAYERS}layer"}
LOG_DIR=${LOG_DIR:-"$PROBE_ROOT/logs"}

mkdir -p "$LOG_DIR"

if [[ ! -f "$DATA_JSON" ]]; then
    echo "ERROR: data_json not found: $DATA_JSON" >&2
    exit 1
fi

# Discover task names from the data JSON.
TASKS=$(python3 -c "
import json, sys
with open('$DATA_JSON') as f: d = json.load(f)
print('\n'.join(sorted({x.get('task_name','all') for x in d})))
")
echo "[probe] tasks: $(echo $TASKS | tr '\n' ' ')"

# ---- Stage 1: forward pass + tensor dump ----
echo "===== Stage 1: forward pass + tensor dump ====="
PARALLEL_GPUS=${STAGE1_PARALLEL_GPUS:-$CUDA_VISIBLE_DEVICES}
IFS=',' read -ra GPU_ARR <<< "$PARALLEL_GPUS"
NUM_GPUS=${#GPU_ARR[@]}
i=0
for TASK in $TASKS; do
    GPU=${GPU_ARR[$((i % NUM_GPUS))]}
    echo "[GPU $GPU] $TASK"
    CUDA_VISIBLE_DEVICES=$GPU python probing/probing_mcq_dataset.py \
        --model-base "$MODEL_PATH" \
        --data-json "$DATA_JSON" \
        --use_sound_pclm "$USE_SOUND_PCLM" \
        --pclm_exclude_final "$PCLM_EXCLUDE_FINAL" \
        --expose-layers "$EXPOSE_LAYERS" \
        --output-dir "${PROBE_ROOT}/paralinguistic_probe_eval" \
        --probe_save_dir "${PROBE_ROOT}/probing_tensors" \
        --task "$TASK" \
        --reload_per_task true \
        > "${LOG_DIR}/${TASK}.log" 2>&1 &
    i=$((i + 1))
    # Throttle to NUM_GPUS in flight at once.
    if (( i % NUM_GPUS == 0 )); then wait; fi
done
wait

# ---- Stage 2: build probe caches ----
echo "===== Stage 2: build probe caches ====="
python probing/build_probe_cache.py --probing_root "$PROBE_ROOT" --task all

# ---- Stage 3: train MLP probes ----
echo "===== Stage 3: train probes (${PROBE_LAYERS}-layer MLP) ====="
python probing/train_probe.py \
    --task all \
    --probing_root "$PROBE_ROOT" \
    --num_layers "$PROBE_LAYERS" \
    --results_dir_name "$PROBE_RESULTS_DIRNAME"

echo ""
echo "[probe] Done. Results: $PROBE_ROOT/$PROBE_RESULTS_DIRNAME"
echo "[probe] Plot: python probing/plot_curves.py --probing_root $PROBE_ROOT --results_dir $PROBE_RESULTS_DIRNAME"
