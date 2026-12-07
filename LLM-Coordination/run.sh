GAME=TODO # GAME can be ['hanabi_agent', 'overcooked_agent', 'collab_capture', 'collab_escape']
ROOT=/workspace
MODEL_NAME=MODEL_NAME
MODEL_PORT=MODEL_PORT
NUM_TRIALS=256

cd src/agentic_evals
rm debug.log
mkdir -p $MODEL_NAME/${GAME}_result
setsid python ${GAME}_benchmarking.py \
	--model_name $ROOT/$MODEL_NAME \
	--model_path http://localhost:$MODEL_PORT/v1/ \
	--num_trials $NUM_TRIALS > $MODEL_NAME/${GAME}_benchmarking.log 2>&1 &
echo "evaluating on $GAME......"