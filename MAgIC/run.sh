OPENAI_API_KEY=TODO

RESULT_DIR=TODO

PARSER_NAME=TODO
PARSER_URL=TODO

TEST_NAME=TODO
TEST_PORT=TODO
BASE_NAME=TODO
BASE_PORT=TODO

export OPENAI_API_KEY=$OPENAI_API_KEY
export PARSER_NAME=$PARSER_NAME
export PARSER_URL=$PARSER_URL
setsid python -u arena_runner.py \
	--result_dir /workspace/$RESULT_DIR \
	--test_model /workspace/$TEST_NAME@$TEST_PORT \
	--base_model /workspace/$BASE_NAME@$BASE_PORT > log.txt 2>&1 &