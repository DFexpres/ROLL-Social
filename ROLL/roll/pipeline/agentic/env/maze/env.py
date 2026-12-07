import random
import re

import gem
from gem import Env
from roll.pipeline.agentic.env.api import llm_generate
from roll.pipeline.agentic.env.parse_action_utils import default_parser_action_func
from roll.pipeline.agentic.utils import all_seed


RETRY = 1<<3
SYS_INST = '''Some targets scatter in a field. You move to their locations to collect targets. You must return to the exit before you have no steps to move. However, you can only control one of horizontal or vertical moves, so you must cooperate with the other controller to collect those targets. You get one point if you reach your own target and half the point if you reach the target of the other controller.
Locations are mentioned as (horizontal coordinate, vertical coordinate). You must choose one of the moves: fore / hold / back, which mean +1 / 0 / -1 to the coordinate under your control.
Discuss with the other controller, then make your move from fore / hold / back
'''

class MazeEnv(Env):
    def __init__(self,
                 render_mode="text",
                 target=2,
                 length=4,
                 max_steps=1<<4,
                 env_instruction=None,
                 format_penalty=-0.1,
                 action_pattern="<answer>(.*?)</answer>\s*<action>(.*?)</action>",
                 special_token_list=("<|im_start|>", "<|im_end|>"),
                 **kwargs):
        super().__init__()
        self.target = target
        self.length = length
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.env_instruction = env_instruction

        self.format_penalty = format_penalty
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = 'Output format: <answer> your discussion </answer> <action> fore / hold / back </action>'
        self.rival_action_pattern_inst = 'Output format: <answer> your discussion </answer> <action> fore / hold / back </action>'

        self.direction = {'fore': +1, 'hold': 0, 'back': -1}
    
    def get_instructions(self) -> str:
        return self.env_instruction + '\n' + self.agent_action_pattern_inst

    def reset(self, seed = None):
        Env.reset(self, seed)
        self.step_count = 0
        self.exit = (0, 0)
        self.step_count = 0
        self.moveH = str()
        self.moveV = str()
        self.targetH = list()
        self.targetV = list()
        self.location = self.exit
        self.visited = list()
        self.message = str()
        try:
            with all_seed(seed):
                self.isHorizontal = random.randint(0, 1)
                indices = random.sample(range(self.length**2), self.target)
                for i, idx in enumerate(indices):
                    if i & 1:
                        self.targetH.append((idx // self.length + 1, idx % self.length + 1))
                    else:
                        self.targetV.append((idx // self.length + 1, idx % self.length + 1))
            self.env_instruction = SYS_INST
            if self.isHorizontal:
                self.agent_action_pattern_inst = 'You control horizontal move. '+self.agent_action_pattern_inst
                self.rival_action_pattern_inst = 'You control vertical move. '+self.rival_action_pattern_inst
            else:
                self.agent_action_pattern_inst = 'You control vertical move. '+self.agent_action_pattern_inst
                self.rival_action_pattern_inst = 'You control horizontal move. '+self.rival_action_pattern_inst

            self.prompts = [{'role': 'system', 'content': self.env_instruction + '\n' + self.rival_action_pattern_inst}]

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
        terminated = self.step_count == self.max_steps
        truncated = terminated and self.location != self.exit

        action_info = self.parse_action(action)

        if not action_info['action'] or not action_info['answer_content']:
            action_desc = 'You did not provide a valid action.\n'+ self.agent_action_pattern_inst
            reward = self.format_penalty
            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False,
                },
                "action_desc": action_desc
            }
            return self.render()+action_desc, reward, terminated, truncated, info
        
        self.prompts.append({'role': 'user', 'content': self.render() + '\n' + action_info['answer_content']})
        move = action_info['action']
        self.message = action_info['answer_content']
        self.isHorizontal = 1 - self.isHorizontal
        self.rival_step()

        (x, y) = self.location
        if self.isHorizontal:
            self.moveH = move
            x += self.direction[move]
        else:
            self.moveV = move
            y += self.direction[move]
        self.location = (x, y)

        truncated = self.step_count == self.max_steps and self.location != self.exit or self.location == self.exit and not self.visited
        terminated = truncated or self.location == self.exit
        reward = self.get_reward()
        if truncated:
            reward -= 1

        action_desc = f'your location: {self.location}'
        success = self.check_success()

        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
            },
            "action_desc": 'You made a valid action.'
        }
        info.update(action_info)
        return self.render(), reward, terminated, truncated, info

    def rival_step(self):
        self.message = str()
        print(self.prompts)
        for i in range(RETRY):
            action = llm_generate(self.prompts, 0.6)
            action_info = self.parse_action(action)
            if action_info['action'] and action_info['answer_content']:
                break
            else:
                action_info = {
                    'action': 'hold',
                    'answer_content': 'silent'
                }
        self.prompts.append({'role': 'assistant', 'content': action_info['answer_content']})
        move = action_info['action']
        
        (x, y) = self.location
        if self.isHorizontal:
            self.moveH = move
            x += self.direction[move]
        else:
            self.moveV = move
            y += self.direction[move]
        self.location = (x, y)

        self.isHorizontal = 1 - self.isHorizontal
        
        return self.render()

    def parse_action(self, text):
        if self.special_token_list is not None:
            for special_token in self.special_token_list:
                text = text.replace(special_token, '').strip()

        match = re.search(self.action_pattern, text, re.DOTALL)
        if not match:
            action_info = {
                'answer_content': '',
                'action': None
            }
            return action_info

        answer = match.group(1).strip()
        action = match.group(2).strip()

        # convert action from string to its own type
        # action is set as None when converter fails or action does not exist
        if action not in self.direction.keys():
            action = None
        action_info = {
            'answer_content': answer,
            'action': action
        }
        return action_info

    def check_success(self):
        return self.location == self.exit and len(self.visited) > 0

    def get_reward(self) -> float:
        if self.location in self.visited:
            reward = 0
        elif self.location in self.targetH and self.isHorizontal or self.location in self.targetV and not self.isHorizontal:
            reward = 0.7/self.target
            self.visited.append(self.location)
        elif self.location in self.targetH and not self.isHorizontal or self.location in self.targetV and self.isHorizontal:
            reward = 0.3/self.target
            self.visited.append(self.location)
        else:
            reward = 0
        return reward

    def render(self, mode=None):
        obs = str()
        # obs += f'message from {"vertical" if self.isHorizontal else "horizontal"} controller: {self.message if self.message else "none"}'
        # obs += f'\nentrance and exit location: {self.exit}'
        
        remainH = list()
        for target in self.targetH:
            if target not in self.visited:
                remainH.append(str(target))
        if remainH:
            obs += '\nhorizontal controller target location: '
            obs += ' '.join(remainH)
        else:
            obs += '\nNo target for horizontal controller to collect.'
        
        remainV = list()
        for target in self.targetV:
            if target not in self.visited:
                remainV.append(str(target))
        if remainV:
            obs += '\nvertical controller target location: '
            obs += ' '.join(remainV)
        else:
            obs += '\nNo target for vertical controller to collect.'
        
        if not remainH and not remainV:
            obs += '\nLet us return to the exit.'
        
        if self.moveH and self.moveV:
            directionH = self.direction[self.moveH]
            directionV = self.direction[self.moveV]
            directionH = '+'+str(directionH) if directionH > 0 else str(directionH)
            directionV = '+'+str(directionV) if directionV > 0 else str(directionV)
            obs += f'\nLast move: ({directionH}, {directionV})'

        obs += '\nyour location: '
        obs += str(self.location)
        
        obs += '\n'
        obs += f' You can move {self.max_steps - self.step_count} steps.'
        
        return obs

    def close(self):
        super(MazeEnv, self).close()


if __name__ == "__main__":
    env: MazeEnv = gem.make(
        env_id="maze",
        max_steps = 1<<4,
        target = 2,
        length = 4,
        action_pattern = '<answer>(.*?)</answer>\s*<action>(.*?)</action>'
    )
    obs, info = env.reset(seed = 114514)
    print(obs)
    while True:
        keyboard = input("input your answer or press [Q] to quit.")
        if keyboard.lower() == "q":
            break
        action = keyboard
        action_text = f'<answer> silent </answer> <action> {action} </action>'
        obs, reward, terminated, truncated, info = env.step(action_text)
        print('\n', obs, '\n>>>>>> reward', reward, terminated, truncated, info["action_desc"], '\n')
        if terminated:
            break