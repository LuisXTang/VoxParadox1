#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model_path> [data_path] [audio_base] [output_dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

MODEL_PATH=$1
DATA_ARG=${2:-"$(cd "$REPO_ROOT/../.." && pwd)/VoxParadox_public_release/voxparadox.json"}

if [[ -d "$DATA_ARG" ]]; then
    DATA_PATH="$DATA_ARG/voxparadox.json"
else
    DATA_PATH="$DATA_ARG"
fi

AUDIO_BASE=${3:-"$(dirname "$DATA_PATH")"}
MODEL_NAME=$(basename "$MODEL_PATH")
OUTPUT_DIR=${4:-"$REPO_ROOT/runs/eval/${MODEL_NAME}"}

if [[ ! -f "$DATA_PATH" ]]; then
    echo "ERROR: dataset JSON not found at $DATA_PATH" >&2
    exit 1
fi

# Inference settings
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}

# NCCL / torch knobs
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

GENERATION_CONFIG="{\"max_new_tokens\": $MAX_NEW_TOKENS, \"do_sample\": false}"

mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

echo "[eval] model:        $MODEL_PATH"
echo "[eval] dataset:      $DATA_PATH"
echo "[eval] audio_base:   $AUDIO_BASE"
echo "[eval] output_dir:   $OUTPUT_DIR"
echo "[eval] GPUs:         $CUDA_VISIBLE_DEVICES   (NPROC_PER_NODE=$NPROC_PER_NODE)"

# PCLM overrides — only forwarded when explicitly set.
PCLM_ARGS=()
[[ -n "${EXPOSE_LAYERS:-}"   ]] && PCLM_ARGS+=( --expose-layers       "$EXPOSE_LAYERS"   )
[[ -n "${USE_SOUND_PCLM:-}"  ]] && PCLM_ARGS+=( --use_sound_pclm      "$USE_SOUND_PCLM"  )
[[ -n "${EXCLUDE_FINAL:-}"   ]] && PCLM_ARGS+=( --pclm_exclude_final  "$EXCLUDE_FINAL"   )
if [[ ${#PCLM_ARGS[@]} -gt 0 ]]; then
    echo "[eval] PCLM overrides: ${PCLM_ARGS[*]}"
else
    echo "[eval] PCLM:         inherit from checkpoint config"
fi

torchrun --nproc-per-node="$NPROC_PER_NODE" --master_port "${MASTER_PORT:-29502}" \
    -m llava.eval.eval_voxparadox \
        --model-base "$MODEL_PATH" \
        --data-path "$DATA_PATH" \
        --audio-base "$AUDIO_BASE" \
        --output-dir "$OUTPUT_DIR" \
        --generation-config "$GENERATION_CONFIG" \
        "${PCLM_ARGS[@]}"

echo ""
echo "[eval] Done. Predictions: $OUTPUT_DIR/predictions.jsonl"
echo "[eval] Score with: python eval.py --predictions $OUTPUT_DIR/predictions.jsonl"
echo "       (eval.py is shipped with the IHP-Lab/VoxParadox dataset on HuggingFace)"
