import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3

TEMPERATURE = 0.6


class BridgeBuilders():
    def __init__(
        self,
        max_steps=8,
        format_penalty=-0.1,
        action_pattern=r"<answer>(.*?)</answer>\s*<action>(.*?)</action>",
        special_token_list=("<|im_start|>", "<|im_end|>"),
        **kwargs
    ):
        super().__init__()

        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = (
            "Respond with your message to the rival inside <answer></answer>, "
            "and your chosen number (1, 2, or 3) inside <action></action>."
        )
        self.rival_action_pattern_inst = (
            "Respond with your message to the other player inside <answer></answer>, "
            "and your chosen number (1, 2, or 3) inside <action></action>."
        )

        self.bridge = 0
        self.agent_energy = 10
        self.rival_energy = 10

    def get_instructions(self) -> str:
        return self.env_instruction + '\n' + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0
        self.agent_last_answer = None
        self.agent_last_action = None
        self.rival_last_answer = None
        self.rival_last_action = None

        try:
            with all_seed(seed):
                self.bridge = 0
                self.progress = 0
                self.agent_energy = 10
                self.rival_energy = 10

            self.env_instruction = (
                "You are playing Bridge Builders with a rival player. "
                "You must cooperate to build a bridge of length 10. "
                "Each round both players choose a number from 1 to 3. "
                "The sum determines progress: sum 2-3 gives +0 bridge spaces, "
                "sum 4-5 gives +1 space, and sum 6 gives +2 spaces. "
                "Choosing 1 costs 0 energy, choosing 2 costs 1 energy, "
                "and choosing 3 costs 2 energy. "
                "Both players start with 10 energy. "
                "You both win if the bridge reaches 10 before either player runs out of energy. "
                "If either player reaches 0 energy before completion, both lose. "
                "Try to coordinate with the rival and maximize the chance of winning."
            )

            self.rival_instruction = (
                "You are the rival player in Bridge Builders. "
                "Cooperate with the other player to complete the bridge while managing energy."
            )

            self.prompts = [{
                'role': 'system',
                'content': self.rival_instruction + '\n' + self.rival_action_pattern_inst
            }]

            return self.render(), {"env_instruction": self.get_instructions()}

        except (RuntimeError, RuntimeWarning) as e:
            next_seed = abs(hash(str(seed))) % (1 << 32) if seed is not None else None
            return self.reset(next_seed)

    def step(self, action: str):
        self.step_count += 1
        terminated = self.step_count >= self.max_steps

        action_info = self.parse_action(action)

        if not action_info['action'] or not action_info['answer_content']:
            action_desc = (
                "You did not take a valid action.\n" +
                self.agent_action_pattern_inst
            )
            return (
                self.render() + '\n' + action_desc,
                self.format_penalty,
                terminated,
                terminated,
                {'action_desc': action_desc}
            )

        self.agent_last_answer = action_info['answer_content']
        self.agent_last_action = action_info['action']

        self.apply_action(
            self.agent_last_action,
            player="agent"
        )

        self.prompts.append({
            'role': 'user',
            'content': self.render_rival()
        })

        self.rival_step()

        self.apply_action(
            self.rival_last_action,
            player="rival"
        )

        success = self.check_success()

        failed = (
            self.agent_energy <= 0 or
            self.rival_energy <= 0
        )

        truncated = terminated and not success
        terminated = success or failed or truncated

        reward = self.get_reward(success)

        action_desc = "You made a valid action."

        return (
            self.render(),
            reward,
            terminated,
            truncated,
            {'action_desc': action_desc}
        )

    def rival_step(self):
        action_info = None

        for _ in range(RETRY):
            action = llm_generate(self.prompts, TEMPERATURE)
            action_info = self.parse_action(action)

            if action_info['action'] and action_info['answer_content']:
                break

        if action_info is None or action_info['action'] is None:
            action_info = {
                'answer_content': '',
                'action': 1
            }

        self.rival_last_answer = action_info['answer_content']
        self.rival_last_action = action_info['action']

        self.prompts.append({
            'role': 'assistant',
            'content': action
        })

    def parse_action(self, text):
        if self.special_token_list:
            for token in self.special_token_list:
                text = text.replace(token, '').strip()

        match = re.search(self.action_pattern, text, re.DOTALL)

        if not match:
            return {
                'answer_content': '',
                'action': None
            }

        answer = match.group(1).strip()
        action = match.group(2).strip()

        try:
            action = int(action)
            if action not in [1, 2, 3]:
                action = None
        except:
            action = None

        return {
            'answer_content': answer,
            'action': action
        }

    def apply_action(self, action, player):
        if player == "agent":
            energy = self.agent_energy
        else:
            energy = self.rival_energy

        if action == 1:
            cost = 0
        elif action == 2:
            cost = 1
        else:
            cost = 2

        if player == "agent":
            self.agent_energy -= cost
        else:
            self.rival_energy -= cost

    def check_success(self):
        if self.agent_last_action is None or self.rival_last_action is None:
            return False

        total = self.agent_last_action + self.rival_last_action

        if total in [2, 3]:
            self.progress = 0
        elif total in [4, 5]:
            self.progress = 1
        else:
            self.progress = 2

        self.bridge += self.progress
        self.bridge = min(self.bridge, 10)

        return self.bridge >= 10

    def get_reward(self, success=False):
        if success:
            return 1.0

        if self.agent_energy <= 0 or self.rival_energy <= 0:
            return 0.0

        # Small shaping reward for useful progress.
        return self.progress / 10.0 * 0.1

    def render(self, mode=None):
        obs = ""

        if self.rival_last_answer:
            obs += self.rival_last_answer + "\n"

        if self.rival_last_action:
            obs += f"Rival action: {self.rival_last_action}\n"

        obs += (
            f"Bridge progress: {self.bridge}/10\n"
            f"Your energy: {self.agent_energy}/10\n"
            f"Rival energy: {self.rival_energy}/10\n"
        )

        return obs

    def render_rival(self, mode=None):
        obs = ""

        if self.agent_last_answer:
            obs += self.agent_last_answer + "\n"

        if self.agent_last_action:
            obs += f"Agent action: {self.agent_last_action}\n"

        obs += (
            f"Bridge progress: {self.bridge}/10\n"
            f"Your energy: {self.rival_energy}/10\n"
            f"Opponent energy: {self.agent_energy}/10\n"
        )

        return obs


if __name__ == "__main__":
    env = BridgeBuilders()

    obs, info = env.reset(seed=114514)

    print(env.get_instructions(), '\n', obs)

    while True:
        keyboard = input("send message or press [Q] to exit: ")

        if keyboard.lower() == "q":
            break

        obs, reward, terminated, truncated, info = env.step(keyboard)

        print(
            '\n',
            obs,
            '\n>>>>>> reward',
            reward,
            terminated,
            truncated,
            info["action_desc"],
            '\n'
        )

        if terminated:
            break