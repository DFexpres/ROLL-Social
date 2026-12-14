import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3
TEMPERATURE = 0.6


class TwoGeneralsScheduleEnv(Env):
    """
    Negotiation game:
    Two players secretly have preferences over 7 time slots.
    They negotiate for max 5 rounds.
    Each round:
      - propose one slot
    Final slot is evaluated by both players.

    Action format:
    <answer>message to rival</answer><action>slot: integer 1-7</action>

    Example:
    <answer>I prefer slot 4 because it is valuable for me.</answer><action>4</action>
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
        self.step_penalty = format_penalty / self.max_steps
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = """
Your output must follow:
<answer>your negotiation message</answer>
<action>proposed meeting slot, integer 1-7</action>

"""
        self.rival_action_pattern_inst = """
Respond with:
<answer>your negotiation message</answer>
<action>proposed meeting slot, integer 1-7</action>

You should negotiate to maximize your own score while reaching agreement.
"""

        self.min_pref = 1
        self.max_pref = 10

    def get_instructions(self):
        return self.env_instruction + "\n" + self.agent_action_pattern_inst + f'\nyour own preferences: {self.agent_pref}'

    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0
        self.scores = []

        self.agent_last_answer = None
        self.agent_last_action = None
        self.rival_last_answer = None
        self.rival_last_action = None

        self.final_slot = None

        with all_seed(seed):
            self.agent_pref = {
                i: random.randint(self.min_pref, self.max_pref)
                for i in range(1, 8)
            }

            self.rival_pref = {
                i: random.randint(self.min_pref, self.max_pref)
                for i in range(1, 8)
            }

            self.agreement_bonus = random.randint(5, 15)
            self.win_threshold = random.randint(10, 15)

        self.env_instruction = f"""
You are playing Two Generals' Schedule.

There are 7 possible meeting slots:
1 2 3 4 5 6 7

You secretly know your own preferences.

Rules:
- Each round both players propose one slot.
- After {self.max_steps} rounds, the final chosen slot is evaluated.
- Team score is average preference score plus agreement bonus.

Agreement bonus: {self.agreement_bonus}
Winning threshold: {self.win_threshold}

Your goal is to negotiate a slot that benefits both players.
"""

        self.prompts = [
            {
                "role": "system",
                "content": self.env_instruction +
                "\n" +
                self.rival_action_pattern_inst + f'\nyour own preferences: {self.rival_pref}'
            }
        ]

        return self.render(), {
            "env_instruction": self.get_instructions()
        }

    def step(self, action):

        self.step_count += 1

        terminated = self.step_count >= self.max_steps

        action_info = self.parse_action(action)

        if not action_info["action"] or not action_info["answer_content"]:
            return (
                self.render() + "\nInvalid action.",
                self.format_penalty,
                terminated,
                terminated,
                {
                    "metrics": {
                        "action_is_valid": False,
                        "success": False
                    },
                    "action_desc": "Invalid format."
                }
            )

        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = action_info["action"]

        self.prompts.append({
            "role": "user",
            "content": self.render_rival()
        })

        self.rival_step()

        self.calculate_score()

        success = self.check_success()

        truncated = terminated and not success
        terminated = success or truncated

        reward = self.get_reward()
        reward += self.step_penalty

        if success:
            reward += 1

        return (
            self.render(),
            reward,
            terminated,
            truncated,
            {
                "metrics": {
                    "action_is_valid": True,
                    "success": success
                },
                "action_desc": "Valid negotiation step."
            }
        )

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

        self.prompts.append({
            "role": "assistant",
            "content": action
        })


    def parse_action(self, text):

        for token in self.special_token_list:
            text = text.replace(token, "")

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

            slot = int(raw_action)

            if not (1 <= slot <= 7):
                raise ValueError

            action = slot

        except:
            action = None

        return {
            "answer_content": answer_content,
            "action": action
        }


    def calculate_score(self):

        if self.agent_last_action:
            agent_slot = self.agent_last_action
        else:
            agent_slot = 1

        if self.rival_last_action:
            rival_slot = self.rival_last_action
        else:
            rival_slot = 1


        if agent_slot == rival_slot:
            self.final_slot = agent_slot

        else:
            # disagreement: current compromise is the latest proposer choice
            self.final_slot = rival_slot


        a_score = self.agent_pref[self.final_slot]
        b_score = self.rival_pref[self.final_slot]


        team_score = (
            (a_score + b_score) / 2
        )

        if self.final_slot == agent_slot == rival_slot:
            team_score += self.agreement_bonus

        self.scores.append(team_score)


    def check_success(self):

        if not self.scores:
            return False

        return (
            self.scores[-1] >= self.win_threshold
            and self.agent_last_action
            and self.rival_last_action
            and self.agent_last_action ==
            self.rival_last_action
        )


    def get_reward(self):

        max_score = (
            self.max_pref +
            self.max_pref
        ) / 2 + 15

        min_score = self.min_pref

        if len(self.scores) > 1:
            return (
                self.scores[-1] -
                self.scores[-2]
            ) / (max_score - min_score)

        elif len(self.scores) == 1:
            return (
                self.scores[-1] -
                min_score
            ) / (max_score - min_score)

        return 0


    def render(self, mode=None):

        obs = ""

        if self.rival_last_answer:
            obs += (
                "Rival message: "
                +
                self.rival_last_answer
                +
                "\n"
            )

        if self.rival_last_action:
            obs += (
                "Rival proposal: "
                +
                str(self.rival_last_action)
                +
                "\n"
            )

        obs += f"""
Round: {self.step_count}/{self.max_steps}

Negotiate a mutually beneficial slot.
"""

        return obs


    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:
            obs += (
                "Opponent message: "
                +
                self.agent_last_answer
                +
                "\n"
            )

        if self.agent_last_action:
            obs += (
                "Opponent proposal: "
                +
                str(self.agent_last_action)
                +
                "\n"
            )

        obs += f"""
Round: {self.step_count}/{self.max_steps}

Try to maximize your own utility.
"""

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