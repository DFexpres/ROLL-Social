import sys 
import numpy as np
import argparse
from concurrent.futures import ThreadPoolExecutor

from llm_coordination_agents.CollabEscapeMDP import Game
from llm_coordination_agents.collab_escape_agent import LLMAgent


parser = argparse.ArgumentParser(description='Run Collab Escape benchmark with a specific model.')
parser.add_argument('--model_name', type=str, help='The name of the model to benchmark')
parser.add_argument('--model_path', type=str, help='The path of the model to benchmark')
parser.add_argument('--num_trials', type=int, help='The number of the trial of benchmark')
args = parser.parse_args()

model_name = args.model_name
print(f'Benchmarking model: {model_name}')
model_path = args.model_path
print(f'Benchmarking model: {model_path}')

if __name__ == "__main__":
    results = []
    turn_counts = []
    NUM_TRIALS = args.num_trials
    with ThreadPoolExecutor(max_workers=1<<5) as executor:
        future = [executor.submit(Game().play, model_name, model_path) for i in range(NUM_TRIALS)]
        results = [nt.result()[0] for nt in future]
        turn_counts = [nt.result()[1] for nt in future]    

    wins = results.count('win')
    escape_rate = (wins / NUM_TRIALS)

    # Save to a text file
    with open(f'{model_name.split("/")[-1]}/collab_escape_result.txt', 'w') as f:
        f.write(model_name + '\n')
        f.write(f'Escape Rate: {escape_rate * 100}%\n')
        f.write(f'Average Turns to Escape: {np.mean(turn_counts)}\n')
        f.write(f'Standard Error: {np.std(turn_counts) / np.sqrt(NUM_TRIALS)}\n')
        f.write(f'Turn Counts: {turn_counts}\n')
