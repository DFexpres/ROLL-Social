import random
from typing import Tuple, Any, SupportsFloat, Optional

from datasets import Dataset
from gem.core import Env

from roll.pipeline.agentic.env.api import llm_generate
from roll.pipeline.agentic.env.parse_action_utils import default_parser_action_func

RETRY = 1<<3

TEMPERATURE = 0.6
RIVAL_SYSTEM_INST = 'system instruction for your rival' # TODO

class MapEnv():
    def __init__(
        self,
        render_mode="text",
        max_steps=10,
        format_penalty = -0.1,
        step_penalty = -0.1,
        action_pattern='<think>(.*?)</think>(.*?)$',
        special_token_list=("<|im_start|>", "<|im_end|>"),
        length = 4,
        height = 4,
        num_targets = 2,
        **kwargs
    ):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.step_penalty = step_penalty
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list
        
        self.direction = {
            'left': (-1, 0),
            'right': (+1, 0),
            'up': (0, +1),
            'down': (0, -1)
        }

        self.grid = {
            "_": "empty",
            "O": "target",
            "P": "player",
            "S": "player on target"
        }

        self.length = length
        self.height = height
        self.num_targets = num_targets

    def get_instructions(self) -> str:
        instruction = 'format instruction according to environment' # TODO
        for key in self.grid.keys():
            instruction += f'\n{key}: {self.grid[key]}'
        return instruction

    def reset(self, seed = None):
        Env.reset(self, seed)
        self.step_count = 0
        self.env_instruction = self.get_instructions()
        self.scores = list()
        self.targets = list()
        self.location = (0, 0)
        self.prompts = [{'role': 'system', 'content': RIVAL_SYSTEM_INST}]
        try:
            with all_seed(seed):
                indices = random.sample(range(self.length*self.height), self.num_targets)
                for i, idx in enumerate(indices):
                    self.targets.append((idx % self.length, idx // self.length))
            return self.render(), {"env_instruction": self.get_instructions()}
        except (RuntimeError, RuntimeWarning) as e:
            next_seed = abs(hash(str(seed))) % (1<<32) if seed is not None else None
            return self.reset(next_seed)

    def step(self, action: str):
        metrics_agg_mode = {
            "action_is_effective": "mean",
            "action_is_valid": "mean",
            "success": "last",
            "format_penalty": "mean",
        }

        self.step_count += 1
        terminated = self.step_count >= self.max_steps
        
        action_info = self.parse_action(action)
        action_content = action_info['action_content']
        
        if not self.is_valid(action_content):
            action_desc = 'You did not answer in format.'
            metrics = {
                "action_is_effective": False,
                "action_is_valid": False,
                "success": False,
                "format_penalty": self.format_penalty
            }
            info = {
                "metrics": metrics,
                "metrics_agg_mode": metrics_agg_mode,
                "action_desc": action_desc
            }
            info.update(action_info)
            return self.render()+'\n'+action_desc, self.format_penalty, terminated, terminated, info
        
        self.update_score()
        
        self.prompts.append({'role': 'user', 'content': action_content})
        self.rival_step()
        
        action_is_effective = self.is_effective()
        success = self.check_success()
        truncated = terminated and not success
        terminated = terminated or success
        
        reward = scores[-1] if len(self.scores) > 0 else 0
        
        return self.render(), reward, terminated, truncated, info
    
    def rival_step(self):
        for _ in range(RETRY):
            action = llm_generate(self.prompts, TEMPERATURE)
            action_content = action_info['action_content']
            if self.is_valid(action_content):
                break
            action_content = 'default'
        self.prompts.append({'role': 'assistant', 'content': action_content})
        self.update_score()

    def parse_action(self, text):
        return default_parser_action_func(text, self.action_pattern, None, self.special_token_list)

    def render(self, mode=None):
        obs = self.get_env()
        obs += self.prompts[-1]['content'] if len(self.prompts) > 2 else ''
        return obs
    
    def is_valid(self, text):
        return text in self.direction.keys()
    
    def is_effective(self):
        return True
    
    def check_success(self):
        return not self.targets
    
    def update_score(self, text):
        x, y = self.location
        x += self.direction[text][0]
        y += self.direction[text][1]
        self.location = (x, y)
        
        score = 0
        for i, (tx, ty) in enumerate(self.targets):
            if (tx, ty) == self.location:
                self.targets = self.targets[:i] + self.targets[i+1:]
                score = 1 / self.num_targets
                break
        self.scores.append(score)
    
    def get_env(self):
        room = str()
        for y in range(self.height):
            for x in range(self.length):
                if (x, y) in self.targets and (x, y) == self.location:
                    room += 'S'
                elif (x, y) in self.targets:
                    room += 'O'
                elif (x, y) == self.location:
                    room += 'P'
                else:
                    room += '_'
            room += '\n'
        return room + self.env_instruction