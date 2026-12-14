import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3

TEMPERATURE = 0.6


class MachineCalibrationEnv(Env):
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
        self.step_penalty = format_penalty / self.max_steps
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your message to the other player.</answer>\n"
            "<action>{parameter} {value}</action>\n"
            "Example:\n"
            "<answer>I think temperature should decrease.</answer>\n"
            "<action>temperature 6</action>"
        )

        self.rival_action_pattern_inst = (
            "You are the rival player. "
            "Choose one machine parameter to adjust.\n"
            "Output:\n"
            "<answer>Your reasoning.</answer>\n"
            "<action>{parameter} {value}</action>"
        )

        self.parameters = ["temperature", "pressure", "speed"]

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst


    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0
        self.scores = []

        self.agent_last_answer = None
        self.agent_last_action = None

        self.rival_last_answer = None
        self.rival_last_action = None

        try:
            with all_seed(seed):

                # random hidden ideal values
                self.target = {
                    "temperature": random.randint(3, 8),
                    "pressure": random.randint(2, 6),
                    "speed": random.randint(5, 10),
                }

                self.current = {
                    "temperature": random.randint(0, 10),
                    "pressure": random.randint(0, 10),
                    "speed": random.randint(0, 10),
                }

                self.max_score = 30
                self.min_score = -30


            self.env_instruction = f"""
You are playing Machine Calibration.

Goal:
Tune the machine to the hidden ideal configuration.

The machine has three parameters:
temperature: 0-10
pressure: 0-10
speed: 0-10

Players alternate making adjustments.
After each adjustment, the machine gives feedback:
- too high
- too low
- correct

Current machine state:
{self.current}

The hidden target is unknown.

Score:
Exact match: 30 points.
Each unit away from the target: -2 points.

The team wins when the final score reaches 20 or higher.

Cooperate by sharing observations and gradually tuning the machine.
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
                        "success": False
                    },
                    "action_desc": "Invalid format"
                }
            )


        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = action_info["action"]


        self.apply_action(self.agent_last_action)


        self.prompts.append(
            {
                "role": "user",
                "content": self.render_rival()
            }
        )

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
                "action_desc": "Valid adjustment"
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

        self.rival_last_answer = action_info["answer_content"]
        self.rival_last_action = action_info["action"]

        self.apply_action(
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


        answer = match.group(1).strip()
        action = match.group(2).strip()


        try:

            parts = action.lower().split()

            parameter = parts[0]
            value = int(parts[1])

            if parameter not in self.parameters:
                raise ValueError

            if value < 0 or value > 10:
                raise ValueError

            action = {
                "parameter": parameter,
                "value": value
            }

        except:

            action = None


        return {
            "answer_content": answer,
            "action": action
        }



    def apply_action(self, action):

        if action is None:
            return

        self.current[
            action["parameter"]
        ] = action["value"]



    def calculate_score(self):

        distance = sum(
            abs(
                self.current[k]
                -
                self.target[k]
            )
            for k in self.parameters
        )

        score = 30 - 2 * distance

        self.scores.append(score)



    def check_success(self):

        if not self.scores:
            return False

        return self.scores[-1] == self.max_score



    def get_reward(self):

        if len(self.scores) > 1:

            reward = (
                self.scores[-1]
                -
                self.scores[-2]
            ) / 60

        elif len(self.scores) == 1:

            reward = (
                self.scores[-1]
                -
                self.min_score
            ) / 60

        else:

            reward = 0


        return reward



    def feedback(self):

        result = []

        for k in self.parameters:

            if self.current[k] > self.target[k]:
                result.append(
                    f"{k}: too high"
                )

            elif self.current[k] < self.target[k]:
                result.append(
                    f"{k}: too low"
                )

            else:
                result.append(
                    f"{k}: correct"
                )

        return "\n".join(result)



    def render(self, mode=None):

        obs = ""

        if self.rival_last_answer:
            obs += self.rival_last_answer + "\n"

        if self.rival_last_action:
            obs += (
                f"Rival action: "
                f"{self.rival_last_action}\n"
            )

        obs += (
            f"Current machine state:\n"
            f"{self.current}\n"
        )

        obs += (
            "Feedback:\n"
            + self.feedback()
        )

        return obs



    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:
            obs += self.agent_last_answer + "\n"

        if self.agent_last_action:
            obs += (
                f"Agent action: "
                f"{self.agent_last_action}\n"
            )

        obs += (
            f"Current machine state:\n"
            f"{self.current}\n"
        )

        obs += (
            "Feedback:\n"
            + self.feedback()
        )

        return obs



if __name__ == "__main__":

    env = MachineCalibrationEnv()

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