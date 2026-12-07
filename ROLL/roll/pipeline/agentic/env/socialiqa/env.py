import json
import random

import gem
from gem import Env
from roll.pipeline.agentic.env.parse_action_utils import default_parser_action_func
from roll.pipeline.agentic.utils import all_seed

NUM_OPTIONS = 3


class SocialIQAEnv(Env):
    def __init__(self,
                 render_mode="text",
                 env_instruction=None,
                 format_penalty=-0.1,
                 action_pattern="<<(.*?)>>",
                 special_token_list=("<|im_start|>", "<|im_end|>"),
                 **kwargs):
        super().__init__()
        self.render_mode = render_mode
        self.env_instruction = str()

        self.format_penalty = format_penalty
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list
    
    def get_instructions(self) -> str:
        return self.question

    def load_data(self) -> str:
        questions = list()
        answers = list()
        labels = list()
        with open('roll/pipeline/agentic/env/socialiqa/dev.jsonl', 'r') as f:
            lines = f.readlines()
        with open('roll/pipeline/agentic/env/socialiqa/dev-labels.lst', 'r') as f:
            labels = f.readlines()
        labels = [int(c) for c in labels]
        for idx in range(len(lines)):
            sample = json.loads(lines[idx])
            questions.append(sample['context'] + '\n' + sample['question'])
            answers.append([sample[f'answer{chr(i+ord("A"))}'] for i in range(NUM_OPTIONS)])
        return questions, answers, labels

    def reset(self, seed = None):
        Env.reset(self, seed)
        order = list(range(NUM_OPTIONS))
        questions, answers, labels = self.load_data()
        try:
            with all_seed(seed):
                idx = random.randint(0, len(labels)-1)
                random.shuffle(order)
            self.label = chr(order[labels[idx]-1]+ord('A'))
            self.question = questions[idx]
            answers_ord = [answers[idx][i] for i in range(NUM_OPTIONS)]
            self.answers = [str() for _ in range(NUM_OPTIONS)]
            for i in range(NUM_OPTIONS):
                self.answers[order[i]] = answers_ord[i]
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

        action_info = self.parse_action(action)
        option = action_info['action_content'].strip(' ')
        valid = option.upper() in [chr(i+ord('A')) for i in range(len(self.answers))]
        if not valid:
            action_desc = 'You did not give a letter as your answer.'
            metrics = {
                "action_is_effective": valid,
                "action_is_valid": valid,
                "success": False,
                "format_penalty": self.format_penalty
            }
            reward = self.format_penalty
        elif option.upper() != self.label:
            action_desc = 'wrong answer'
            metrics = {
                "action_is_effective": valid,
                "action_is_valid": valid,
                "success": False,
                "format_penalty": 0
            }
            reward = 0
        else:
            action_desc = 'correct answer'
            metrics = {
                "action_is_effective": valid,
                "action_is_valid": valid,
                "success": True,
                "format_penalty": 0
            }
            reward = 1
        info = {
            "metrics": metrics,
            "metrics_agg_mode": metrics_agg_mode,
            "action_desc": action_desc
        }
        info.update(action_info)

        return self.render(), reward, valid, False, info

    def parse_action(self, text):
        return default_parser_action_func(text, self.action_pattern, None, self.special_token_list)

    def render(self, mode=None):
        obs = self.question
        for i, option in enumerate(self.answers):
            obs += f'\n{chr(i+ord("A"))}. {option}'
        return obs

    def close(self):
        super(SocialIQAEnv, self).close()


if __name__ == "__main__":
    env: SocialIQAEnv = gem.make(
        env_id="socialiqa",
        action_pattern = '<<(.*?)>>'
    )
    for seed in range(1<<10):
        obs, info = env.reset(seed)
        print(obs)
        while True:
            keyboard = input("input your answer or press [Q] to quit.")
            if keyboard.lower() == "q":
                break
            action = keyboard
            action_text = f'<< {action} >>'
            obs, reward, terminated, truncated, info = env.step(action_text)
            print('\n', obs, '\n>>>>>> reward', reward, terminated, truncated, info["action_desc"], '\n')
            if terminated:
                break
        if keyboard.lower() == "q":
            break