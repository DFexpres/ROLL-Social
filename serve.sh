#!/bin/bash

LOG_DIR=/workspace/vLLM
MODELs=(
	/workspace/MODEL_NAME_1
	/workspace/MODEL_NAME_2
	/workspace/MODEL_NAME_3
)
GPU_IDs=(GPU_ID_1 GPU_ID_2 GPU_ID_3)
VLLM_PORTs=(PORT_1 PORT_2 PORT_3)

set +e
rm -r $LOG_DIR
set -e


for i in "${!MODELs[@]}"; do
    MODEL="${MODELs[$i]}"
    GPU_ID="${GPU_IDs[$i]}"
    VLLM_PORT="${VLLM_PORTs[$i]}"

	TIMESTAMP=$(date +"%Y%m%d-%H%M")
	mkdir -p $LOG_DIR/$TIMESTAMP

	echo "from $MODEL initiating $[i+1]th model..."
	setsid env CUDA_VISIBLE_DEVICES=$GPU_ID vllm serve $MODEL \
		--port $VLLM_PORT \
		> $LOG_DIR/$TIMESTAMP/vllm_monitor-$VLLM_PORT.log 2>&1 &
done

sleep 100

for i in "${!MODELs[@]}"; do
    GPU_ID="${GPU_IDs[$i]}"
	echo "model on GPU No.$GPU_ID:"
	nvidia-smi -i $GPU_ID
done