from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from llm_coordination_agents.overcooked_action_manager import LLMActionManager
from overcooked_ai_py.mdp.actions import Action, Direction
import time 
import numpy as np 
from tqdm import tqdm 
import argparse
from concurrent.futures import ThreadPoolExecutor

import os
import json
print(os.getpid())

def main(index, layout_name, model_name, model_path):
    file_name = f'{model_name.split("/")[-1]}/overcooked_agent_result/{index}.json'
    if os.path.exists(file_name):
        file = open(file_name, 'r')
        data = json.load(file)
        file.close()
        return data['score']
    data = {
        'model': 'LLM',
        'process': list(),
        'score': 0
    }
    mdp = OvercookedGridworld.from_layout_name(layout_name)
    am = [LLMActionManager(mdp, 'player_0', layout_name, model_name, model_path), LLMActionManager(mdp, 'player_1', layout_name, model_name, model_path)]
    state = mdp.get_standard_start_state()
    # print(am[0].llm_agent.model)
    data['model'] = str(am[0].llm_agent.model)
    # print(action)
    # game_messages[action_manager.player_id] = message 
    score = 0
    NUM_TICKS = 400
    for tick in range(NUM_TICKS):
        joint_action = [Action.STAY] * 2

        for i in range(2):
            action, message = am[i].get_next_move(state, '')
            joint_action[i] = action 
        # print(joint_action)
        # Apply overcooked game logic to get state transition
        prev_state = state
        state, sparse_reward, shaped_reward = mdp.get_state_transition(
            prev_state, joint_action
        )
        info = {
            'sparse_reward_by_agent': sparse_reward, 
            'shaped_reward_by_agent': shaped_reward
        }
            
        # Update score based on soup deliveries that might have occured
        curr_reward = sparse_reward
        score += curr_reward
        if tick % 50 == 0:
            print(f"Current Score: {score}")
        # print("Current Tick is: ", tick+1)
        # print(mdp.state_string(state))
        # print(f"Current score is : {score}")
        data['process'].append(
            {
                'tick': tick+1,
                'state': str(mdp.state_string(state)),
                'score': score
            }
        )
        # time.sleep(0.5) # Delay to avoid overloading LLM API with calls
    data['score'] = score
    
    file = open(file_name, 'w', encoding='UTF-8')
    json.dump(data, file, ensure_ascii=False, indent='\t')
    file.close()
        
    return score
    

parser = argparse.ArgumentParser(description='Run Overcooked benchmark with a specific model.')
parser.add_argument('--model_name', type=str, help='The name of the model to benchmark')
parser.add_argument('--model_path', type=str, help='The path of the model to benchmark')
parser.add_argument('--num_trials', type=int, help='The number of the trial of benchmark')
args = parser.parse_args()

model_name = args.model_name
print(f'Benchmarking model: {model_name}')
model_path = args.model_path
print(f'Benchmarking model: {model_path}')


if __name__ == '__main__':
    LAYOUTS = ['forced_coordination', 'cramped_room', 'counter_circuit_o_1order', 'asymmetric_advantages', 'coordination_ring']
    NUM_TRIALS = args.num_trials
    layouts_trials = LAYOUTS * NUM_TRIALS
    layouts_trials = layouts_trials[:NUM_TRIALS]
    
    with ThreadPoolExecutor(max_workers=1<<5) as executor:
        future = [executor.submit(main, i, layout_name, model_name, model_path) for i, layout_name in enumerate(layouts_trials)]
        scores = [f.result() for f in future]
    
    with open(f'{model_name.split("/")[-1]}/overcooked_agent_result.txt', 'w') as f:
        f.write(f"MODEL: {model_name}\n",)
        f.write(f"MEAN SCORE: {np.mean(scores)}\n")
        f.write(f"STD ERROR: {np.std(np.array(scores)) / np.sqrt(NUM_TRIALS)}\n")
        f.write(f"SAMPLE SCORES: {scores}\n")
    '''
    layout_scores = dict()
    for layout_name in LAYOUTS:
        layout_scores[layout_name] = list()
    for layout_name, score in scores:
        layout_scores[layout_name].append(score)

    for layout_name in LAYOUTS:
        scores = layout_scores[layout_name]
        with open(f'{model_name.split("/")[-1]}/overcooked_{layout_name}.txt', 'w') as f:
            f.write(f"MODEL: {model_name}\n",)
            f.write(f"MEAN SCORE: {np.mean(scores)}\n")
            f.write(f"STD ERROR: {np.std(np.array(scores)) / np.sqrt(NUM_TRIALS)}\n")
            f.write(f"SAMPLE SCORES: {scores}\n")
    '''

    
