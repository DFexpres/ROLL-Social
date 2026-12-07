import random

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1<<3

TEMPERATURE = 0.2

class EnvName():
    def __init__(
        self,
        max_steps=8,
        format_penalty=-0.1,
        action_pattern=r"<answer>(.*?)</answer>\s*<action>(.*?)</action>",
        special_token_list=("<|im_start|>", "<|im_end|>")
        # specific environment parameters
        # TODO
        # for example min_p and max_p
        **kwargs
    ):
        super().__init__()

        # basic environment parameters
        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.step_penalty = format_penalty / self.max_steps # urge agent to succeed in fewer steps
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = 'describe output format for the agent' # TODO
        self.rival_action_pattern_inst = 'describe output format for the rival' # TODO

        # specific environment parameters
        # TODO

    def get_instructions(self) -> str:
        return self.env_instruction + '\n' + self.agent_action_pattern_inst

    # At the start of each training episode, it resets the environment to an initial state and returns the initial observation. If the environment includes uncertainty, randomness can be controlled via a seed.
    def reset(self, seed = None):
        Env.reset(self, seed)
        self.step_count = 0
        self.scores = list()
        self.agent_last_answer = None
        self.agent_last_action = None
        self.rival_last_answer = None
        self.rival_last_action = None
        try:
            # randomize environment with specific parameters to increase diversity
            with all_seed(seed):
                # TODO
                self.p = random.randint(self.min_p, self.max_p) # for example
                pass
            self.env_instruction = 'Introduce game rules and encourage both agents to win as much as possible.' # TODO
            self.prompts = [{'role': 'system', 'content': self.env_instruction + '\n' + self.rival_action_pattern_inst}]
            return self.render(), {"env_instruction": self.get_instructions()}
        except (RuntimeError, RuntimeWarning) as e:
            next_seed = abs(hash(str(seed))) % (1<<32) if seed is not None else None
            return self.reset(next_seed)

    # After the agent executes an action, it updates the environment state, calculates rewards, and determines if the episode has ended.
    def step(self, action: str):
        self.step_count += 1
        terminated = self.step_count >= self.max_steps
        
        action_info = self.parse_action(action, self.agent_action_pattern)
        if not action_info['action'] or not action_info['answer_content']:
            action_desc = 'You did not take valid action.\n' + self.agent_action_pattern_inst
            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False,
                },
                "action_desc": action_desc
            }
            return self.render()+'\n'+action_desc, self.format_penalty, terminated, terminated, info
        
        self.agent_last_answer = action_info['answer_content']
        self.agent_last_action = action_info['action']
        
        self.prompts.append({'role': 'user', 'content': self.render_rival()})
        self.rival_step()

        self.calculate_score()
        success = self.check_success() # game ends when agent achieved its goal
        truncated = terminated and not success # game truncated if agent failed after max_steps
        terminated = truncated or success # game terminated when agent succeeds or failed after max_steps
        # a good game should have multiple steps so that agent has multiple chances to reach an agreement with its rival. the game should not terminate if agent has not succeeded but still has some steps left.
        
        reward = self.get_reward() + self.step_penalty # urge agent to succeed in fewer steps
        reward += 1 if success else 0

        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
            },
            "action_desc": 'You made a valid action.'
        }
        return self.render(), reward, terminated, truncated, info
    
    # get action of the rival agent powered by LLM.
    # To train the agent, its rival should be encouraged to acquire as much utility as possible.
    def rival_step(self):
        for _ in range(RETRY):
            action = llm_generate(self.prompts, TEMPERATURE)
            action_info = self.parse_rival_action(action)
            if action_info['action'] and action_info['answer_content']:
                break
            else:
                action_info = 'default'        
        self.rival_last_answer = action_info['answer_content']
        self.rival_last_action = action_info['action']
        self.prompts.append({'role': 'assistant', 'content': action})

    # parse text with regex action_pattern to extract specific semantic action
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
        
        # action_pattern has two parts
        # <answer>: agent may talk to its rival in string
        # <action>: agent takes action in action space. it could be integer or whatever type.
        answer = match.group(1).strip()
        action = match.group(2).strip()

        # convert action from string to its own type
        # action is set as None when converter fails or action does not exist
        try:
            action = convert(action)
        except:
            action = None        
        action_info = {
            'answer_content': answer_content,
            'action': action
        }
        return action_info

    # parse text with regex action_pattern to extract specific semantic action
    def parse_rival_action(self, text):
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
        
        # action_pattern has two parts
        # <answer>: agent may talk to its rival in string
        # <action>: agent takes action in action space. it could be integer or whatever type.
        answer = match.group(1).strip()
        action = match.group(2).strip()

        # convert action from string to its own type
        # action is set as None when converter fails or action does not exist
        try:
            action = convert(action)
        except:
            action = None        
        action_info = {
            'answer_content': answer,
            'action': action
        }
        return action_info

    # calculate according to current situation
    def calculate_score(self):
        # TODO
        self.scores.append(score)
    
    # success means perfection without any space for improvement
    def check_success(self):
        # TODO
        pass
    
    # give agent reward usually between 0 and 1
    def get_reward(self) -> float:
        # TODO
        # reward for each steps is a differential value showing the improvement of the score
        # reward should not be the absolute value of the score, otherwise agent can dawdle for more reward
        # the score MUST come from the rival's language-conditioned decision (checklist #1/#2):
        # do NOT let a number the agent emitted alone determine it, or the policy will
        # drop the message and collapse to emitting only that number.
        # never return a random value and never gate reward on message length alone.
        if len(self.scores) > 1:
            reward = (self.scores[-1] - self.scores[-2]) / (max_score - min_score)
        elif len(self.scores) == 1:
            reward = (self.scores[-1] - min_score) / (max_score - min_score)
        else:
            reward = 0
        return reward

    # Visualizes the environment state for agent
    def render(self, mode=None):
        # Agent and rival can see its own context, so only the most recent round of conversation needs visualization. Complete history unnecessarily costs too much and should be avoided.
        # Surface the rival's MESSAGE (rival_last_answer) so the agent must read language;
        # avoid exposing a raw rival number the agent could react to without reading (checklist #2).
        # TODO
        obs = str()
        if self.rival_last_answer:
            obs += self.rival_last_answer
        if self.rival_last_action:
            obs += f'action: {self.rival_last_action}'
        obs += 'extra necessary description'
        return obs

    # Visualizes the environment state for rival
    def render_rival(self, mode=None):
        # Agent and rival can see its own context, so only the most recent round of conversation needs visualization. Complete history unnecessarily costs too much and should be avoided.
        # TODO
        obs = str()
        if self.agent_last_answer:
            obs += self.agent_last_answer
        if self.agent_last_action:
            obs += f'action: {self.agent_last_action}'
        obs += 'necessary extra description'
        return obs

# keep this part for test
if __name__ == "__main__":
    env = EnvName()
    obs, info = env.reset(seed=114514)
    print(env.get_instructions(), '\n', obs)
    while True:
        keyboard = input("send message or press [Q] to exit: ")
        if keyboard.lower() == "q":
            break
        action = keyboard
        action_text = action
        obs, reward, terminated, truncated, info = env.step(action_text)
        print('\n', obs, '\n>>>>>> reward', reward, terminated, truncated, info["action_desc"], '\n')
        if terminated:
            break