#!/bin/bash
export VILA_DATASETS=audio_test

MODEL_PATH=$1
CONV_MODE=$2
TASK=$3
THINK_MODE=$4
NPROC_PER_NODE=$5
MODEL_NAME=$(basename $MODEL_PATH)
OUTPUT_DIR=${OUTPUT_DIR:-"runs/eval/${MODEL_NAME}/$TASK/audio"}

EXPOSE_LAYERS=${EXPOSE_LAYERS:-"5,15,25,30"}
EXCLUDE_FINAL=${EXCLUDE_FINAL:-false}
USE_SOUND_PCLM=${USE_SOUND_PCLM:-true}
TXT_OUT_DIR=${TXT_OUT_DIR:-"$OUTPUT_DIR/txt_base_${TASK}"}  

mkdir -p "$TXT_OUT_DIR"


# NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}
GENERATION_CONFIG='{"max_new_tokens": 64, "do_sample": false}'

torchrun --nproc-per-node=$NPROC_PER_NODE --master_port "${MASTER_PORT:-29502}" \
    llava/eval/eval_audio_bench.py \
    --model-base $MODEL_PATH \
    --conv-mode $CONV_MODE \
    --task $TASK \
    --think-mode $THINK_MODE \
    --generation-config "$GENERATION_CONFIG" \
    --output-dir $OUTPUT_DIR \
    --txt-out-dir "$TXT_OUT_DIR" \
    --expose-layers "$EXPOSE_LAYERS" \
    --pclm_exclude_final "$EXCLUDE_FINAL" \
    --use_sound_pclm "$USE_SOUND_PCLM" \