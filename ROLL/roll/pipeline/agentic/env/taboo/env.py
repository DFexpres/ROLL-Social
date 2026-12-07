import json
import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate


RETRY = 1 << 4
TEMPERATURE = 0.6


class TabooEnv(Env):
    """
    Taboo game environment.

    The agent is the Clue Giver.
    The rival LLM agent is the Guesser.

    Agent goal:
        Provide a clue that allows the rival to guess the target word.

    Constraints:
        - The clue cannot contain the target word.
        - The clue cannot contain taboo words.
    """

    def __init__(
        self,
        max_steps=8,
        format_penalty=-0.1,
        action_pattern=r"<answer>(.*?)</answer>",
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
            "Output your clue in the format: "
            "<answer>your clue</answer>. "
            "Do not include the target word or taboo words."
        )

        self.rival_action_pattern_inst = (
            "Output your guess in square brackets. "
            "For example: [guess]. "
            "Think about the clue before guessing."
        )

        # simplified built-in taboo dictionary
        with open('roll/pipeline/agentic/env/taboo/words.json', 'r', encoding='utf-8') as f:
            self.words = json.load(f)

    def get_instructions(self):
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)

        self.step_count = 0
        self.scores = []

        self.agent_last_answer = None
        self.rival_last_answer = None

        try:
            with all_seed(seed):
                self.category = random.choice(list(self.words.keys()))
                self.target = random.choice(
                    list(self.words[self.category].keys())
                )
                self.taboo = self.words[self.category][self.target]

            self.env_instruction = f"""
You are playing Taboo.
The word to guess is a {self.category} named [{self.target}]
Taboo words: {', '.join(self.taboo)}.
Your teammate needs to guess the hidden word.
Give useful clues without saying:
1. The hidden word itself.
2. Any taboo words.
The goal is to make the guesser correctly identify the hidden word.
"""

            self.prompts = [
                {
                    "role": "system",
                    "content":
                        f"""
You are the Guesser in Taboo.

Guess the hidden word from clues.
Explain your reasoning briefly, then output your final guess
inside square brackets.

{self.rival_action_pattern_inst}
"""
                }
            ]

            return self.render(), {
                "env_instruction": self.get_instructions()
            }

        except (RuntimeError, RuntimeWarning):
            next_seed = (
                abs(hash(str(seed))) % (1 << 32)
                if seed is not None else None
            )
            return self.reset(next_seed)

    def step(self, action):

        self.step_count += 1

        terminated = self.step_count >= self.max_steps

        action_info = self.parse_action(action)

        if not action_info["answer_content"]:
            action_desc = "Invalid clue format."
            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False,
                    "format_penalty": self.format_penalty
                },
                "action_desc": action_desc
            }

            return (
                self.render() + '\n' + action_desc,
                self.format_penalty,
                terminated,
                terminated,
                info
            )

        clue = action_info["answer_content"]

        # check taboo violation
        invalid = False

        for word in [self.target] + self.taboo:
            if word.lower() in clue.lower():
                invalid = True

        if invalid:
            action_desc = "The clue contains forbidden words."
            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False,
                    "format_penalty": self.format_penalty
                },
                "action_desc": action_desc
            }

            return (
                self.render() + '\n' + action_desc,
                self.format_penalty,
                terminated,
                terminated,
                info
            )


        self.agent_last_answer = clue

        self.prompts.append(
            {
                "role": "user",
                "content": clue
            }
        )

        self.rival_step()


        success = self.check_success()

        self.calculate_score()

        truncated = terminated and not success
        terminated = terminated or success


        reward = self.get_reward()

        if success:
            reward += 1

        reward += self.step_penalty


        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
            },
            "action_desc":
                "Correct guess."
                if success
                else "The guess was wrong."
        }


        return (
            self.render(),
            reward,
            terminated,
            truncated,
            info
        )


    def rival_step(self):

        guess = None

        for _ in range(RETRY):

            output = llm_generate(
                self.prompts,
                TEMPERATURE
            )

            match = re.search(
                r"\[(.*?)\]",
                output,
                re.DOTALL
            )

            if match:
                guess = match.group(1).strip()
                break


        if guess is None:
            guess = "unknown"


        self.rival_last_answer = guess

        self.prompts.append(
            {
                "role": "assistant",
                "content": output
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
                "answer_content": ""
            }

        return {
            "answer_content":
                match.group(1).strip()
        }


    def calculate_score(self):

        if self.rival_last_answer is None:
            score = 0
        elif (
            self.rival_last_answer.lower()
            == self.target.lower()
        ):
            score = 1
        else:
            score = 0

        self.scores.append(score)


    def check_success(self):

        return (
            self.rival_last_answer is not None
            and
            self.rival_last_answer.lower()
            == self.target.lower()
        )


    def get_reward(self):

        if len(self.scores) > 1:
            return (
                self.scores[-1]
                -
                self.scores[-2]
            )

        if len(self.scores) == 1:
            return self.scores[-1]

        return 0


    def render(self, mode=None):

        obs = ""

        if self.rival_last_answer:
            obs += (
                "Guesser's guess: "
                + self.rival_last_answer
            )

        if not obs:
            obs = "Provide a clue."

        return obs


    def render_rival(self, mode=None):

        obs = ""

        if self.agent_last_answer:
            obs += self.agent_last_answer

        return obs



if __name__ == "__main__":

    env = TabooEnv()

    obs, info = env.reset(seed=114514)

    print(env.get_instructions())
    print(obs)

    while True:

        keyboard = input(
            "send clue or press [Q] to exit: "
        )

        if keyboard.lower() == "q":
            break

        action = (
            "<answer>"
            + keyboard
            + "</answer>"
        )

        obs, reward, terminated, truncated, info = env.step(action)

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