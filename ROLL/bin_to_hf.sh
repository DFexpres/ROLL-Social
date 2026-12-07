#!/bin/bash

GAME=ABILITY
ROOT=/workspace
BASE_MODEL=MODEL_NAME
CHECKPOINT=$ROOT/ROLL/$GAME
CHECKPOINT_STEP=NUM_CHECK

echo "checkpoint to safetensors..."
latest_dir=$(find $CHECKPOINT -maxdepth 1 | sort | tail -n 1)
echo "checkpoint at $latest_dir/checkpoint-$CHECKPOINT_STEP"
CUDA_VISIBLE_DEVICES=1 python bin_to_safetensors.py \
	--base_path $ROOT/$BASE_MODEL \
	--bin_path $latest_dir/checkpoint-$CHECKPOINT_STEP \
	--hf_path $latest_dir/$BASE_MODEL-$GAME-round$CHECKPOINT_STEP