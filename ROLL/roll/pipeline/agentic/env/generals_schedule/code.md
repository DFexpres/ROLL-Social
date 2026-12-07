```python
import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3
TEMPERATURE = 0.6


class TwoGeneralsScheduleEnv(Env):
    """
    Two Generals' Schedule

    A negotiation game:
    - Two players secretly have preference scores over 7 time slots.
    - Each round the agent and rival propose one slot and may reveal one preference.
    - After max rounds they must select a final slot.
    - Reward is based on average utility + agreement bonus.
    """

    def __init__(
        self,
        max_steps=5,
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

        self.agent_action_pattern_inst = """
Output format:
<answer>
Your negotiation message to the other player.
You may reveal one preference value.
</answer>
<action>
A proposed time slot number (1-7).
</action>
"""

        self.rival_action_pattern_inst = """
You are the rival player.
Negotiate honestly but try to maximize your own preference score.
Output:
<answer>
Your negotiation message.
</answer>
<action>
Your proposed time slot number (1-7).
</action>
"""

        self.min_preference = 1
        self.max_preference = 10

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0

        self.agent_last_answer = None
        self.agent_last_action = None

        self.rival_last_answer = None
        self.rival_last_action = None

        self.final_slot = None

        self.agent_history = []
        self.rival_history = []

        try:
            with all_seed(seed):

                self.agent_preferences = {
                    i: random.randint(
                        self.min_preference,
                        self.max_preference
                    )
                    for i in range(1, 8)
                }

                self.rival_preferences = {
                    i: random.randint(
                        self.min_preference,
                        self.max_preference
                    )
                    for i in range(1, 8)
                }

                self.agreement_bonus = random.randint(5, 15)
                self.win_threshold = random.randint(10, 15)

            self.env_instruction = f"""
You are playing Two Generals' Schedule.

There are 7 possible meeting slots:

1 2 3 4 5 6 7

You secretly know your own preference scores:

{self.agent_preferences}

The rival has another hidden preference table.

Rules:
- Each round both players propose one slot.
- Players may reveal one preference during negotiation.
- After {self.max_steps} rounds, the final proposed slot is selected.
- Team score = average of both players' preference scores for the chosen slot.
- Agreement bonus = {self.agreement_bonus}.
- Winning requires team score >= {self.win_threshold}.

Goal:
Find a compromise slot that maximizes the joint score.
"""

            self.prompts = [
                {
                    "role": "system",
                    "content":
                    self.env_instruction
                    + "\n"
                    + self.rival_action_pattern_inst
                }
            ]

            return self.render(), {
                "env_instruction": self.get_instructions()
            }

        except (RuntimeError, RuntimeWarning):

            next_seed = (
                abs(hash(str(seed))) % (1 << 32)
                if seed is not None
                else None
            )

            return self.reset(next_seed)

    def step(self, action: str):

        self.step_count += 1

        terminated = self.step_count >= self.max_steps

        action_info = self.parse_action(action)

        if not action_info["action"] or not action_info["answer_content"]:

            return (
                self.render()
                + "\nInvalid action.\n"
                + self.agent_action_pattern_inst,
                self.format_penalty,
                terminated,
                terminated,
                {
                    "metrics": {
                        "action_is_valid": False,
                        "success": False,
                    },
                    "action_desc": "Invalid action format."
                }
            )

        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = action_info["action"]

        self.agent_history.append(
            self.agent_last_action
        )

        self.prompts.append(
            {
                "role": "user",
                "content": self.render_rival()
            }
        )

        self.rival_step()

        success = self.check_success()

        truncated = terminated and not success

        terminated = terminated or success

        reward = self.get_reward()

        return (
            self.render(),
            reward,
            terminated,
            truncated,
            {
                "metrics": {
                    "action_is_valid": True,
                    "success": success,
                },
                "action_desc":
                    "Negotiation action completed."
            }
        )

    def rival_step(self):

        for _ in range(RETRY):

            action = llm_generate(
                self.prompts,
                TEMPERATURE
            )

            action_info = self.parse_action(action)

            if (
                action_info["action"]
                and action_info["answer_content"]
            ):
                break

        if not action_info["action"]:
            action_info["action"] = random.randint(1, 7)

        self.rival_last_answer = (
            action_info["answer_content"]
        )

        self.rival_last_action = (
            action_info["action"]
        )

        self.rival_history.append(
            self.rival_last_action
        )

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

        answer = match.group(1).strip()

        action = match.group(2).strip()

        try:

            action = int(action)

            if action < 1 or action > 7:
                action = None

        except:

            action = None

        return {
            "answer_content": answer,
            "action": action
        }

    def check_success(self):

        if self.step_count < self.max_steps:
            return False

        if (
            self.agent_last_action is None
            or self.rival_last_action is None
        ):
            return False

        # Final slot is the last negotiated proposal.
        self.final_slot = (
            self.agent_last_action
        )

        agent_score = (
            self.agent_preferences[self.final_slot]
        )

        rival_score = (
            self.rival_preferences[self.final_slot]
        )

        team_score = (
            agent_score + rival_score
        ) / 2

        return (
            team_score + self.agreement_bonus
            >= self.win_threshold
        )

    def get_reward(self):

        if (
            self.agent_last_action is None
            or self.rival_last_action is None
        ):
            return 0

        slot = self.agent_last_action

        agent_score = (
            self.agent_preferences[slot]
        )

        rival_score = (
            self.rival_preferences[slot]
        )

        team_score = (
            agent_score + rival_score
        ) / 2

        total_score = (
            team_score
            + self.agreement_bonus
        )

        max_score = (
            self.max_preference
            + self.agreement_bonus
        )

        reward = total_score / (
            max_score + 1
        )

        if self.check_success():

            reward = min(
                1.0,
                reward + 0.2
            )

        return reward

    def render(self, mode=None):

        obs = ""

        if self.rival_last_answer:

            obs += (
                "Rival message: "
                + self.rival_last_answer
                + "\n"
            )

        if self.rival_last_action:

            obs += (
                "Rival proposed slot: "
                + str(self.rival_last_action)
                + "\n"
            )

        obs += (
            f"Round {self.step_count}/{self.max_steps}\n"
        )

        obs += (
            "Continue negotiating and seek a "
            "mutually beneficial meeting time."
        )

        return obs

    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:

            obs += (
                "Agent message: "
                + self.agent_last_answer
                + "\n"
            )

        if self.agent_last_action:

            obs += (
                "Agent proposed slot: "
                + str(self.agent_last_action)
                + "\n"
            )

        obs += (
            "Choose proposals strategically "
            "to maximize your own utility."
        )

        return obs


if __name__ == "__main__":

    env = TwoGeneralsScheduleEnv()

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

        obs, reward, terminated, truncated, info = (
            env.step(keyboard)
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
