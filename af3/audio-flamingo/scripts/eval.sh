#!/bin/bash
# Upstream AF3 evaluation wrapper. For VoxParadox eval, prefer
# `scripts/eval_voxparadox.sh` which handles the public dataset directly.
#
# Usage:
#   bash scripts/eval.sh <model_path> [task]
#
# Example:
#   bash scripts/eval.sh nvidia/audio-flamingo-3 VoxParadox-AQA
#
# Requires the task to be registered in llava/eval/registry_audio.yaml and
# the underlying test JSON to exist on disk in the AF3 native format.

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model_path> [task]" >&2
    echo "  task must be registered in llava/eval/registry_audio.yaml" >&2
    exit 2
fi

# Environment variables
export NCCL_DEBUG=WARN
export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export VILA_DATASETS=audio_test

# Configs
THINK_MODE=${THINK_MODE:-false}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}

MODEL_PATH=$1
TASK=${2:-VoxParadox-AQA}

echo "Submitting job for task: $TASK"
sh scripts/eval/eval_audio.sh "$MODEL_PATH" auto "$TASK" "$THINK_MODE" "$NPROC_PER_NODE"
