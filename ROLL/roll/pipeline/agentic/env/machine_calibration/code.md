```python
import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3
TEMPERATURE = 0.6


class MachineCalibrationEnv(Env):
    """
    Cooperative hidden-target calibration game.

    Two agents alternate adjusting different machine parameters.
    The goal is to discover and reach the hidden ideal settings.
    """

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

        self.agent_action_pattern_inst = """
Output your response in this format:
<answer>
Explain your reasoning and communicate observations.
</answer>
<action>
parameter,value
</action>

parameter must be one of:
temperature, pressure, speed

value must be an integer from 0 to 10.
"""

        self.rival_action_pattern_inst = """
You are the second calibration engineer.
Respond in this format:
<answer>
Explain your calibration reasoning.
</answer>
<action>
parameter,value
</action>

Adjust only one parameter each turn.
"""

        self.min_value = 0
        self.max_value = 10

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0

        self.agent_last_answer = None
        self.agent_last_action = None
        self.rival_last_answer = None
        self.rival_last_action = None

        self.history = []

        try:
            with all_seed(seed):
                self.target = (
                    random.randint(5, 8),
                    random.randint(2, 5),
                    random.randint(6, 9),
                )

                self.temperature = random.randint(0, 10)
                self.pressure = random.randint(0, 10)
                self.speed = random.randint(0, 10)

                self.turn_parameter = random.choice(
                    ["temperature", "pressure", "speed"]
                )

            self.env_instruction = f"""
You are calibrating a machine together with another engineer.

Machine parameters:
Temperature: 0-10
Pressure: 0-10
Speed: 0-10

The machine has hidden ideal settings.
Your team must discover them using feedback.

Current machine:
Temperature: {self.temperature}
Pressure: {self.pressure}
Speed: {self.speed}

Rules:
- Each turn an engineer changes exactly one parameter.
- After an adjustment, the machine gives feedback:
  Too high / Too low / Correct.
- Engineers must share observations.
- The final score depends on distance from the hidden target.

Goal:
Reach a final score of at least 20 points.
"""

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
                    "action_desc": "Invalid format.",
                },
            )

        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = action_info["action"]

        feedback = self.apply_action(
            self.agent_last_action
        )

        self.history.append(
            ("agent", self.agent_last_action, feedback)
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
                "action_desc": feedback,
            },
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

        feedback = self.apply_action(
            self.rival_last_action
        )

        self.history.append(
            ("rival", self.rival_last_action, feedback)
        )

        self.prompts.append(
            {
                "role": "assistant",
                "content": action,
            }
        )

    def apply_action(self, action):
        try:
            parameter, value = action

            value = int(value)

            if parameter == "temperature":
                self.temperature = value
                target = self.target[0]

            elif parameter == "pressure":
                self.pressure = value
                target = self.target[1]

            elif parameter == "speed":
                self.speed = value
                target = self.target[2]

            else:
                return "Invalid parameter."

            if value > target:
                return f"{parameter}: Too high."

            elif value < target:
                return f"{parameter}: Too low."

            else:
                return f"{parameter}: Correct."

        except:
            return "Invalid adjustment."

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
                "action": None,
            }

        answer = match.group(1).strip()
        action = match.group(2).strip()

        try:
            parameter, value = [
                x.strip().lower()
                for x in action.split(",")
            ]

            value = int(value)

            if (
                parameter not in
                [
                    "temperature",
                    "pressure",
                    "speed",
                ]
                or value < 0
                or value > 10
            ):
                raise ValueError

            action = (
                parameter,
                value
            )

        except:
            action = None

        return {
            "answer_content": answer,
            "action": action,
        }

    def check_success(self):

        score = self.calculate_score()

        return score >= 20

    def calculate_score(self):

        distance = (
            abs(self.temperature - self.target[0])
            +
            abs(self.pressure - self.target[1])
            +
            abs(self.speed - self.target[2])
        )

        if distance == 0:
            return 30

        return 30 - 2 * distance

    def get_reward(self):

        score = self.calculate_score()

        normalized = (
            score + 30
        ) / 60

        if normalized < 0:
            normalized = 0

        if normalized > 1:
            normalized = 1

        return normalized

    def render(self, mode=None):

        obs = ""

        if self.rival_last_answer:
            obs += self.rival_last_answer + "\n"

        if self.rival_last_action:
            obs += (
                f"Rival adjusted: "
                f"{self.rival_last_action}\n"
            )

        obs += f"""
Current machine:
Temperature: {self.temperature}
Pressure: {self.pressure}
Speed: {self.speed}

Previous feedback:
"""

        if self.history:
            obs += "\n".join(
                [
                    f"{x[0]}: {x[2]}"
                    for x in self.history[-4:]
                ]
            )

        return obs

    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:
            obs += self.agent_last_answer + "\n"

        if self.agent_last_action:
            obs += (
                f"Agent adjusted: "
                f"{self.agent_last_action}\n"
            )

        obs += f"""
Current machine:
Temperature: {self.temperature}
Pressure: {self.pressure}
Speed: {self.speed}
"""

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
            "\n",
        )

        if terminated:
            break
```
