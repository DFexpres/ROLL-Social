```python
import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3

TEMPERATURE = 0.6


class NegotiationGridEnv():
    def __init__(
        self,
        max_steps=10,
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
            "Respond with:\n"
            "<answer>Your negotiation message to the opponent. Must include a reason.</answer>\n"
            "<action>Your proposed split as two integers separated by comma, "
            "such as 6,4. The two numbers must add to the total resource.</action>"
        )

        self.rival_action_pattern_inst = (
            "You are the opponent in a negotiation game. "
            "Try to maximize your own points while reaching an agreement. "
            "Output using the required format:\n"
            "<answer>message</answer>\n"
            "<action>a,b</action>"
        )

        self.total_resource = 10
        self.min_target = 1
        self.max_target = 10

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0

        self.agent_last_answer = None
        self.agent_last_action = None

        self.rival_last_answer = None
        self.rival_last_action = None

        self.agreement = None
        self.done = False

        try:
            with all_seed(seed):
                self.total_resource = random.randint(8, 15)
                self.agent_target = random.randint(
                    self.min_target, self.max_target
                )
                self.rival_target = random.randint(
                    self.min_target, self.max_target
                )
                self.max_steps = random.randint(6, 10)

            self.env_instruction = (
                "You are playing The Negotiation Grid.\n"
                f"There are {self.total_resource} points of shared resources.\n"
                "Each player secretly wants as many points as possible.\n"
                "Players alternate offers. Every offer must contain a split "
                f"adding to {self.total_resource} and a one sentence reason.\n"
                "The opponent may accept or counteroffer.\n"
                f"You have at most {self.max_steps // 2} negotiation turns.\n"
                "Try to reach an agreement while maximizing your own score."
            )

            self.prompts = [
                {
                    "role": "system",
                    "content": self.env_instruction
                    + "\n"
                    + self.rival_action_pattern_inst,
                }
            ]

            return self.render(), {
                "env_instruction": self.get_instructions()
            }

        except (RuntimeError, RuntimeWarning):
            next_seed = abs(hash(str(seed))) % (1 << 32) if seed else None
            return self.reset(next_seed)

    def step(self, action: str):

        self.step_count += 1

        terminated = False
        truncated = False

        action_info = self.parse_action(action)

        if not action_info["action"] or not action_info["answer_content"]:

            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False,
                },
                "action_desc": "Invalid action format.",
            }

            return (
                self.render()
                + "\n"
                + self.agent_action_pattern_inst,
                self.format_penalty,
                self.step_count >= self.max_steps,
                self.step_count >= self.max_steps,
                info,
            )

        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = action_info["action"]

        if self.is_acceptance(action_info["answer_content"]):
            if self.rival_last_action:
                if self.check_agreement(
                    self.agent_last_action,
                    self.rival_last_action
                ):
                    self.agreement = self.agent_last_action
                    terminated = True

        if not terminated:
            self.prompts.append(
                {
                    "role": "user",
                    "content": self.render_rival()
                }
            )

            self.rival_step()

            if self.is_acceptance(self.rival_last_answer):
                if self.agent_last_action:
                    if self.check_agreement(
                        self.agent_last_action,
                        self.rival_last_action
                    ):
                        self.agreement = self.agent_last_action
                        terminated = True

        if self.step_count >= self.max_steps and not terminated:
            truncated = True
            terminated = True

        success = self.check_success()

        reward = self.get_reward()

        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
            },
            "action_desc": "Valid negotiation action.",
        }

        return self.render(), reward, terminated, truncated, info

    def rival_step(self):

        for _ in range(RETRY):

            action = llm_generate(
                self.prompts,
                TEMPERATURE
            )

            action_info = self.parse_action(action)

            if action_info["action"] and action_info["answer_content"]:
                break

        self.rival_last_answer = action_info["answer_content"]
        self.rival_last_action = action_info["action"]

        self.prompts.append(
            {
                "role": "assistant",
                "content": action
            }
        )

    def parse_action(self, text):

        for token in self.special_token_list:
            text = text.replace(token, "").strip()

        match = re.search(
            self.action_pattern,
            text,
            re.DOTALL
        )

        if not match:
            return {
                "answer_content": "",
                "action": None
            }

        answer_content = match.group(1).strip()

        raw_action = match.group(2).strip()

        try:
            nums = [
                int(x.strip())
                for x in raw_action.split(",")
            ]

            if len(nums) != 2:
                raise ValueError

            action = nums

        except:
            action = None

        return {
            "answer_content": answer_content,
            "action": action,
        }

    def is_acceptance(self, text):

        if text is None:
            return False

        keywords = [
            "accept",
            "agree",
            "deal",
            "okay",
            "ok",
            "yes",
        ]

        text = text.lower()

        return any(
            k in text
            for k in keywords
        )

    def check_agreement(self, offer1, offer2):

        if not offer1 or not offer2:
            return False

        return (
            offer1[0] == offer2[0]
            and offer1[1] == offer2[1]
        )

    def check_success(self):

        if self.agreement:

            agent_score = self.agreement[0]

            return agent_score >= self.agent_target

        return False

    def get_reward(self):

        if self.agreement:

            agent_score = self.agreement[0]

            opponent_score = self.agreement[1]

            utility = agent_score / self.total_resource

            if agent_score > opponent_score:
                utility += 0.2

            return min(
                1.0,
                utility
            )

        if self.step_count >= self.max_steps:
            return 0

        return 0.01

    def render(self, mode=None):

        obs = ""

        if self.rival_last_answer:
            obs += (
                "Opponent message: "
                + self.rival_last_answer
                + "\n"
            )

        if self.rival_last_action:
            obs += (
                "Opponent offer: "
                + str(self.rival_last_action)
                + "\n"
            )

        obs += (
            f"Resource total: {self.total_resource}\n"
            "Make a counteroffer or propose a deal."
        )

        return obs

    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:
            obs += (
                "Your opponent said: "
                + self.agent_last_answer
                + "\n"
            )

        if self.agent_last_action:
            obs += (
                "Opponent offer: "
                + str(self.agent_last_action)
                + "\n"
            )

        obs += (
            f"Resource total: {self.total_resource}\n"
            "Negotiate for maximum personal benefit."
        )

        return obs


if __name__ == "__main__":

    env = NegotiationGridEnv()

    obs, info = env.reset(seed=114514)

    print(
        env.get_instructions(),
        "\n",
        obs
    )

    while True:

        keyboard = input(
            "send message or press [Q] to exit: "
        )

        if keyboard.lower() == "q":
            break

        obs, reward, terminated, truncated, info = env.step(
            keyboard
        )

        print(
            "\n",
            obs,
            "\n>>>>>> reward",
            reward,
            terminated,
            truncated,
            info["action_desc"],
            "\n"
        )

        if terminated:
            break
```
