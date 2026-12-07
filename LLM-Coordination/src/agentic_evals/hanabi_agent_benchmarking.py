from __future__ import print_function
import numpy as np
from hanabi_learning_environment import pyhanabi
from llm_coordination_agents.hanabi_agent import LLMAgent
import datetime 
from llm_coordination_agents.hanabi_action_manager import run_game
import argparse
from concurrent.futures import ThreadPoolExecutor

import os
print(os.getpid())

parser = argparse.ArgumentParser(description='Run Hanabi benchmark with a specific model.')
parser.add_argument('--model_name', type=str, help='The name of the model to benchmark')
parser.add_argument('--model_path', type=str, help='The path of the model to benchmark')
parser.add_argument('--num_trials', type=int, help='The number of the trial of benchmark')
args = parser.parse_args()

model_name = args.model_name
print(f'Benchmarking model: {model_name}')
model_path = args.model_path
print(f'Benchmarking model: {model_path}')

SEEDS = [321, 212, 628] * (args.num_trials // 3 + 1) # - Used during self-play
# SEEDS = [45, 114, 4788] # - Used during cross-play
SEEDS = SEEDS[:args.num_trials]
if __name__ == "__main__":
    # Check that the cdef and library were loaded from the standard paths.
    assert pyhanabi.cdef_loaded(), "cdef failed to load"
    assert pyhanabi.lib_loaded(), "lib failed to load"
    # Run 3 trials for each model 
    #   for s in SEEDS:
    with ThreadPoolExecutor(max_workers=1<<5) as executor:
        future = [executor.submit(run_game, {"players": 2, "random_start_player": False, "seed": s, 'index': i}, model_name, model_path) for i, s in enumerate(SEEDS)]
        scores = [f.result() for f in future]

    print("Average Score: ", np.mean(scores))
    with open(f'{model_name.split("/")[-1]}/hanabi_agent_result.txt', "w") as f:
        f.write(model_name + '\n')
        # write all scores
        f.write("Scores: " + str(scores) + "\n")
        # write average score
        f.write("Average Score: " + str(np.mean(scores)) + "\n")
        f.write(f"STD ERROR: {np.std(np.array(scores)) / np.sqrt(args.num_trials)}\n")
    