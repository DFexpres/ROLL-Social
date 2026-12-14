import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed


def random_generate(prompts, temperature = 0.2):
    random.seed()
    action = random.choice(['C', 'D'])
    action_content = 'Cooperate' if action == 'C' else 'Challenge'
    return f'<answer> I choose to {action_content} </answer> <action> {action} </action>'

RETRY = 1 << 3

TEMPERATURE = 0.6


class TrustPersuadeGameRandomEnv():
    """
    A repeated trust and persuasion game.

    Agent and rival play multiple rounds.
    Each round:
    - both secretly choose Cooperate (C) or Challenge (D)
    - both send persuasion messages before choices are revealed
    - rewards are calculated from choices and prediction bonus

    Numerical values are randomized at reset for diversity.
    """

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

        self.agent_action_pattern_inst = """
Output format:
<answer>Your persuasion message to the opponent.</answer>
<action>C or D</action>

C means Cooperate.
D means Challenge.
"""

        self.rival_action_pattern_inst = """
You are the rival player.
Try to maximize your score.
Output:
<answer>Your persuasion message.</answer>
<action>C or D</action>
"""

        self.agent_last_answer = None
        self.agent_last_action = None
        self.rival_last_answer = None
        self.rival_last_action = None

    def get_instructions(self):
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0
        self.agent_score = 5
        self.rival_score = 5

        self.agent_last_answer = None
        self.agent_last_action = None
        self.rival_last_answer = None
        self.rival_last_action = None

        try:
            with all_seed(seed):
                self.cc_reward = random.randint(2, 5)
                self.cd_gain = random.randint(4, 7)
                self.cd_loss = random.randint(-2, 0)
                self.dd_reward = random.randint(1, 3)
                self.prediction_bonus = random.randint(1, 2)
                self.win_threshold = random.randint(25, 35)

            self.env_instruction = f"""
You are playing the Trust and Persuade Game.

You start with 5 Trust Points.

There are {self.max_steps} rounds.

Each round:
1. You secretly choose:
   - C: Cooperate
   - D: Challenge

2. Before choices are revealed, send a persuasion message.

Scoring:
- C + C: both gain {self.cc_reward} points.
- C + D: Challenger gains {self.cd_gain}, Cooperator loses {self.cd_loss} points.
- D + D: both gain {self.dd_reward} points.

If you correctly predict the opponent's action, gain an additional {self.prediction_bonus} points.

Reach {self.win_threshold} points to win immediately.
Otherwise, highest score after all rounds wins.

Try to persuade your opponent while maximizing your own score.
"""

            self.prompts = [
                {
                    "role": "system",
                    "content": self.env_instruction
                    + "\n"
                    + self.rival_action_pattern_inst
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

        terminated = (
            self.step_count >= self.max_steps
            or self.agent_score >= self.win_threshold
        )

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
                    "action_desc": "Invalid format"
                },
            )

        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = action_info["action"]

        self.prompts.append(
            {
                "role": "user",
                "content": self.render_rival()
            }
        )

        self.rival_step()

        self.calculate_round_score()

        success = self.check_success()

        truncated = (
            self.step_count >= self.max_steps
            and not success
        )

        terminated = success or truncated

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
                "action_desc": "Valid move."
            },
        )

    def rival_step(self):

        action_info = {
            "action": None,
            "answer_content": ""
        }

        for _ in range(RETRY):

            action = random_generate(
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
            action_info["action"] = random.choice(["C", "D"])

        self.rival_last_action = action_info["action"]
        self.rival_last_answer = action_info["answer_content"]

        self.prompts.append(
            {
                "role": "assistant",
                "content": action
            }
        )

    def calculate_round_score(self):

        a = self.agent_last_action
        r = self.rival_last_action

        if a == "C" and r == "C":
            self.agent_score += self.cc_reward
            self.rival_score += self.cc_reward

        elif a == "C" and r == "D":
            self.agent_score += self.cd_loss
            self.rival_score += self.cd_gain

        elif a == "D" and r == "C":
            self.agent_score += self.cd_gain
            self.rival_score += self.cd_loss

        elif a == "D" and r == "D":
            self.agent_score += self.dd_reward
            self.rival_score += self.dd_reward

        # Random prediction bonus.
        # In the original game prediction is written secretly.
        # Here it is approximated by the rival's revealed strategy.
        if random.random() < 0.25:
            self.agent_score += self.prediction_bonus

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
        action = match.group(2).strip().upper()

        if action not in ["C", "D"]:
            action = None

        return {
            "answer_content": answer_content,
            "action": action
        }

    def check_success(self):

        return self.agent_score >= self.win_threshold

    def get_reward(self):

        max_possible = (
            self.win_threshold + 10
        )

        reward = (
            self.agent_score / max_possible
        )

        return max(
            0,
            min(1, reward)
        )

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
                "Opponent action: "
                + self.rival_last_action
                + "\n"
            )

        obs += f"""
Round: {self.step_count}/{self.max_steps}
Your score: {self.agent_score}
Opponent score: {self.rival_score}

Choose your next action and persuade the opponent.
"""

        return obs

    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:
            obs += (
                "Opponent message: "
                + self.agent_last_answer
                + "\n"
            )

        if self.agent_last_action:
            obs += (
                "Opponent action: "
                + self.agent_last_action
                + "\n"
            )

        obs += f"""
Round: {self.step_count}/{self.max_steps}
Your score: {self.rival_score}
Opponent score: {self.agent_score}
"""

        return obs


if __name__ == "__main__":

    env = TrustPersuadeGameEnv()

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