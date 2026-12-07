#!/bin/bash

GAME=ABILITY
ROOT=/workspace
LOG_DIR=$ROOT/vLLM
CONFIG_PATH=agentic_demo/

TRAIN_GPU_DEVICE_ID=6,7
START=0
END=NUM_TRAIN_STEPS
SAVE_STEP=NUM_SAVE_CHECKPOINT_STEPS

set +e
echo "clean ray process"
ray stop
rm -r output
set -e

mkdir -p $LOG_DIR
mkdir -p tensorboard/$GAME

setsid env CUDA_VISIBLE_DEVICES=$TRAIN_GPU_DEVICE_ID python examples/start_agentic_pipeline.py \
	--config_path $CONFIG_PATH \
	--config_name agentic_val_$GAME \
	--save_steps $SAVE_STEP \
	--max_steps `expr $END + 2` \
	> tensorboard/$GAME.log 2>&1 &
echo "use --resume_from_checkpoint if you may"
echo "start training..."