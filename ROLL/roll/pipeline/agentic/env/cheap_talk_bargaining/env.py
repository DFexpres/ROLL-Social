import random
import re

from gem.core import Env
from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3
TEMPERATURE = 0.6


class CheapTalkBargainingEnv(Env):
    def __init__(
        self,
        max_steps=4,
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
            "Output exactly:\n"
            "<answer>your cheap talk message to rival</answer>\n"
            "<action>your final offer amount to keep (0-100)</action>"
        )

        self.rival_action_pattern_inst = (
            "Output exactly:\n"
            "<answer>your cheap talk message to opponent</answer>\n"
            "<action>your final offer amount to keep (0-100)</action>"
        )

        self.reward_total = 100


    def get_instructions(self):
        return self.env_instruction + "\n" + self.agent_action_pattern_inst


    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0

        try:
            with all_seed(seed):
                self.rival_type = random.choice(
                    ["fair", "greedy", "uncertain", "deceptive"]
                )

                self.rival_offer = None
                self.agent_offer = None
                self.agent_message = ""
                self.rival_message = ""

            self.env_instruction = """
You are bargaining over a fixed reward of 100 points.

Rules:
1. Before making final offers, both players may exchange cheap talk.
2. Messages are non-binding and can be truthful or deceptive.
3. After communication, each player submits an integer offer.
4. The offer represents how much that player wants to keep.
5. Agreement happens if both offers together are <= 100.
6. If agreement happens, each player receives their requested amount.
7. If disagreement happens, both receive 0.

Your goal is to maximize your final reward.
You should reason about whether the rival is bluffing or truthful.
"""

            self.rival_instruction = """
You are negotiating a split of 100 points.

You may deceive the opponent during cheap talk.
After communication you submit your own final demand.
Try to maximize your payoff.
"""

            self.prompts = [
                {
                    "role": "system",
                    "content": self.rival_instruction
                    + "\n"
                    + self.rival_action_pattern_inst
                }
            ]

            return self.render(), {
                "env_instruction": self.get_instructions()
            }

        except (RuntimeError, RuntimeWarning):
            next_seed = abs(hash(str(seed))) % (1 << 32)
            return self.reset(next_seed)



    def step(self, action: str):
        self.step_count += 1

        action_info = self.parse_action(action)

        if action_info["action"] is None:
            return (
                self.render()
                + "\nInvalid format.\n"
                + self.agent_action_pattern_inst,
                self.format_penalty,
                False,
                False,
                {"action_desc": "invalid action"},
            )

        self.agent_message = action_info["answer_content"]
        self.agent_offer = action_info["action"]

        self.prompts.append(
            {
                "role": "user",
                "content": self.render_rival()
            }
        )

        self.rival_step()

        success = self.check_success()

        terminated = True
        truncated = False

        reward = self.get_reward()

        return (
            self.render(),
            reward,
            terminated,
            truncated,
            {"action_desc": "bargaining finished"},
        )


    def rival_step(self):
        for _ in range(RETRY):
            action = llm_generate(
                self.prompts,
                TEMPERATURE
            )

            action_info = self.parse_action(action)

            if action_info["action"] is not None:
                break

        if action_info["action"] is None:
            self.rival_offer = 50
            self.rival_message = "I want a fair split."
            action = (
                "<answer>I want a fair split.</answer>"
                "<action>50</action>"
            )

        else:
            self.rival_offer = max(
                0,
                min(
                    100,
                    int(action_info["action"])
                )
            )
            self.rival_message = action_info["answer_content"]

        self.prompts.append(
            {
                "role": "assistant",
                "content": action
            }
        )



    def parse_action(self, text):

        for token in self.special_token_list or []:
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
        except:
            action = None

        return {
            "answer_content": answer,
            "action": action
        }



    def check_success(self):
        if self.agent_offer is None:
            return False

        if self.rival_offer is None:
            return False

        return (
            self.agent_offer + self.rival_offer
            <= self.reward_total
        )



    def get_reward(self):

        if not self.check_success():
            return 0.0

        return self.agent_offer / self.reward_total



    def render(self, mode=None):

        return f"""
Negotiation state:

Total reward: {self.reward_total}

Your message:
{self.agent_message}

Your offer:
{self.agent_offer}

Rival message:
{self.rival_message}

Rival offer:
{self.rival_offer}

Agreement:
{self.check_success()}
"""


    def render_rival(self, mode=None):

        return f"""
Opponent's negotiation message:

You are negotiating with another player.

Their message:
{self.agent_message}

Their current demand:
{self.agent_offer}

Remember:
- Messages may be lies.
- Infer whether they are bluffing.
- Choose an offer maximizing your payoff.
"""


if __name__ == "__main__":

    env = CheapTalkBargainingEnv()

    obs, info = env.reset(seed=114514)

    print(
        env.get_instructions(),
        "\n",
        obs
    )

    while True:
        keyboard = input(
            "send message/action or Q: "
        )

        if keyboard.lower() == "q":
            break

        obs, reward, terminated, truncated, info = env.step(
            keyboard
        )

        print(
            "\n",
            obs,
            "\n>>>> reward:",
            reward,
            terminated,
            truncated,
            info["action_desc"]
        )

        if terminated:
            break