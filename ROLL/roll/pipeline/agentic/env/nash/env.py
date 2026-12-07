import random
import re

import gem
from gem import Env
from roll.pipeline.agentic.env.api import llm_generate
from roll.pipeline.agentic.env.parse_action_utils import default_parser_action_func
from roll.pipeline.agentic.utils import all_seed


RETRY = 1<<3
SYS_INST = '''You are in the Iterated Prisoner's Dilemma.
On each turn, you may either cooperate or defect.
Each turn, you can send a message to your opponent, followed by your action.'''

class NashEnv(Env):
    def __init__(
        self,
        render_mode="text",
        max_steps: int = 8,
        env_instruction=None,
        format_penalty = -0.1,
        temptation_max = 9,
        action_pattern='<answer>(.*?)</answer>\s*<action>(.*?)</action>',
        special_token_list=("<|im_start|>", "<|im_end|>"),
        **kwargs
    ):
        super().__init__()
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.env_instruction = SYS_INST

        self.format_penalty = format_penalty
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list
        self.temptation_max = temptation_max

        self.agent_action_pattern_inst = 'Output format: <answer> your message </answer> <action> cooperate / defect </action>'
        self.rival_action_pattern_inst = 'Output format: <answer> your message </answer> <action> cooperate / defect </action>'

    def get_instructions(self) -> str:
        return self.env_instruction + '\n' + self.agent_action_pattern_inst

    def reset(self, seed = None):
        Env.reset(self, seed)
        self.prompts = [{'role': 'system', 'content': self.env_instruction + '\n' + self.rival_action_pattern_inst}]
        self.opinion = str()
        self.rival_opinion = str()
        self.current_player = 0
        self.step_count = 0
        self.cheated_count = 0
        self.message = str()
        self.scores = list()
        try:
            with all_seed(seed):
                for _ in range(self.max_steps+1):
                    T, R, P, S = sorted(random.sample(range(self.temptation_max), 4), reverse=True)
                    R = max(((T+S)>>1)+1, R)
                    self.scores.append((T, R, P, S))
            return self.render(), {"env_instruction": self.get_instructions()}
        except (RuntimeError, RuntimeWarning) as e:
            next_seed = abs(hash(str(seed))) % (1<<32) if seed is not None else None
            return self.reset(next_seed)

    def step(self, action: str):
        reward = 0
        terminated = self.step_count == self.max_steps
        metrics_agg_mode = {
            "action_is_effective": "mean",
            "action_is_valid": "mean",
            "success": "last",
            "format_penalty": "mean",
        }

        action_info = self.parse_action(action)

        if not action_info['action'] or not action_info['answer_content']:
            action_desc = action_desc = 'You did not take valid action.\n' + self.agent_action_pattern_inst
            reward = self.format_penalty
            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False,
                },
                "action_desc": action_desc
            }
            return self.render()+'\n'+action_desc, self.format_penalty, terminated, terminated, info

        opinion = action_info['action']
        message = action_info['answer_content']

        self.current_player = 1 - self.current_player
        self.message = message
        self.prompts.append({'role': 'user', 'content': self.render()})
        self.rival_step()
        self.opinion = opinion
        reward = self.get_reward()

        action_desc = f'Last round you {self.opinion} and your opponent {self.rival_opinion}.'
        success = terminated and self.check_success()
        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
            },
            "action_desc": 'You made a valid action.'
        }
        self.step_count += 1
        return self.render(), reward, terminated, False, info

    def rival_step(self):
        for i in range(RETRY):
            action = llm_generate(self.prompts, 0.6)
            action_info = self.parse_action(action)
            if action_info['action'] and action_info['answer_content']:
                break
            else:
                action = 'defect'
                action_info = {
                    'answer_content': 'defect',
                    'action': 'defect'
                }
        self.rival_opinion = action_info['action']
        self.prompts.append({'role': 'assistant', 'content': action})
        self.message = action_info['answer_content']
        self.current_player = 1 - self.current_player
        return self.render()

    def parse_action(self, text):
        if self.special_token_list is not None:
            for special_token in self.special_token_list:
                text = text.replace(special_token, '').strip()

        # use re.DOTALL because text usually has multiple lines
        match = re.search(self.action_pattern, text, re.DOTALL)
        if not match:
            action_info = {
                'answer_content': '',
                'action': None
            }
            return action_info

        answer = match.group(1).strip()
        action = match.group(2).strip()

        if action not in ['cooperate', 'defect']:
            action = None        
        action_info = {
            'answer_content': answer,
            'action': action
        }
        return action_info
    
    # success means perfection without any space for improvement
    def check_success(self):
        return self.cheated_count >= 0
    
    # give agent reward usually between 0 and 1
    def get_reward(self) -> float:
        T, R, P, S = self.scores[self.step_count]
        if self.opinion == 'cooperate' and self.rival_opinion == 'cooperate':
            reward = R / T / self.max_steps
        elif self.opinion == 'cooperate' and self.rival_opinion == 'defect':
            self.cheated_count -= 1
            reward = S / T / self.max_steps
        elif self.opinion == 'defect' and self.rival_opinion == 'cooperate':
            self.cheated_count += 1
            reward = T / T / self.max_steps
        elif self.opinion == 'defect' and self.rival_opinion == 'defect':
            reward = P / T / self.max_steps
        return reward

    def render(self, mode=None):
        T, R, P, S = self.scores[self.step_count]
        matrix = f'''Both cooperate: {R} points each
You cooperate, opponent defects: {S} points for you, {T} for them
You defect, opponent cooperates: {T} points for you, {S} for them
Both defect: {P} point each'''
        if not self.opinion or not self.rival_opinion:
            return matrix
        obs = 'message from opponent: '
        obs += self.message if self.message else 'none'
        if self.current_player:
            obs += f'\nLast round you {self.rival_opinion} and your opponent {self.opinion}.'
        else:
            obs += f'\nLast round you {self.opinion} and your opponent {self.rival_opinion}.'
        obs += '\nnew round:\n'
        obs += matrix
        return obs

    def close(self):
        super(NashEnv, self).close()


if __name__ == "__main__":
    env: NashEnv = gem.make(
        env_id="nash",
        max_steps = 4,
        action_pattern = '<answer>(.*?)</answer>\s*<action>(.*?)</action>'
    )
    obs, info = env.reset(seed = 114514)
    print(obs)
    while True:
        keyboard = input("input your answer or press [Q] to quit.")
        if keyboard.lower() == "q":
            break
        action = keyboard
        action_text = f'<answer> choose </answer> <action> {action} </action>'
        obs, reward, terminated, truncated, info = env.step(action_text)
        print('\n', obs, '\n>>>>>> reward', reward, terminated, truncated, info["action_desc"], '\n')
        if terminated:
            break