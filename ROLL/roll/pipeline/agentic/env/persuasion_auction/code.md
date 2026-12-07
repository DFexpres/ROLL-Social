```python
import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3

TEMPERATURE = 0.6


class PersuasionAuctionEnv():
    """
    Two-player persuasion game.

    The agent is the Proposer each step.
    The rival LLM acts as the Responder.
    The goal is to convince the rival to accept proposals while managing Influence Points.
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
<answer>Your short persuasive proposal text to the responder.</answer>
<action>INTEGER</action>

INTEGER is the number of Influence Points you spend (0-5).
Example:
<answer>Choose Plan A because it saves time and helps both of us.</answer>
<action>3</action>
"""

        self.rival_action_pattern_inst = """
You are the responder.
Decide whether to accept or reject the proposal.

Output format:
<answer>Your reasoning.</answer>
<action>accept OR reject</action>
"""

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

                self.initial_ip = random.randint(8, 12)
                self.accept_score = random.randint(1, 3)
                self.reject_score = random.randint(1, 2)
                self.success_score = random.randint(1, 3)

                self.agent_ip = self.initial_ip
                self.rival_ip = self.initial_ip

                self.agent_score = 0
                self.rival_score = 0

                self.total_rounds = random.randint(4, 6)

            self.max_steps = self.total_rounds

            self.env_instruction = f"""
You are playing The Persuasion Auction.

There are two players:
- Proposer (you)
- Responder (controlled by another agent)

At the beginning:
- Each player has {self.initial_ip} Influence Points (IP).
- Players alternate roles in different games.

Each round:
1. The proposer spends 0-{min(5,self.initial_ip)} IP to strengthen an argument.
2. The proposer gives a proposal and the responder decides accept/reject.

If accepted:
- Both players gain {self.success_score} Score.
- The proposer loses all spent IP.

If rejected:
- The responder gains {self.reject_score} Score.
- The proposer loses half of spent IP (rounded down).

After {self.total_rounds} rounds, highest Score wins.
If scores tie, remaining IP decides the winner.

Try to maximize your final utility.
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

            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False
                },
                "action_desc": "Invalid format."
            }

            return (
                self.render(),
                self.format_penalty,
                terminated,
                terminated,
                info
            )

        spend = action_info["action"]

        if spend < 0 or spend > min(5, self.agent_ip):
            info = {
                "metrics": {
                    "action_is_valid": False,
                    "success": False
                },
                "action_desc": "Invalid IP amount."
            }

            return (
                self.render(),
                self.format_penalty,
                terminated,
                terminated,
                info
            )


        self.agent_last_answer = action_info["answer_content"]
        self.agent_last_action = spend

        self.prompts.append(
            {
                "role": "user",
                "content": self.render_rival()
            }
        )

        self.current_spend = spend

        self.rival_step()


        accepted = self.rival_last_action == "accept"

        if accepted:
            self.agent_score += self.success_score
            self.rival_score += self.success_score

            self.agent_ip -= spend

        else:
            self.rival_score += self.reject_score
            self.agent_ip -= spend // 2


        success = self.check_success()

        reward = self.get_reward(accepted)


        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
                "accepted": accepted
            },
            "action_desc": "Proposal processed."
        }


        return (
            self.render(),
            reward,
            terminated,
            False,
            info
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
                and action_info["action"] in ["accept", "reject"]
            ):
                break

            action = None


        if action is None:
            self.rival_last_answer = "I reject."
            self.rival_last_action = "reject"
            return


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


        answer = match.group(1).strip()
        action = match.group(2).strip().lower()


        try:

            if action.isdigit():
                action = int(action)

            elif action in ["accept", "reject"]:
                action = action

            else:
                action = None

        except:
            action = None


        return {
            "answer_content": answer,
            "action": action
        }


    def check_success(self):

        if self.step_count >= self.max_steps:

            if self.agent_score > self.rival_score:
                return True

        return False


    def get_reward(self, accepted):

        score_difference = (
            self.agent_score - self.rival_score
        )

        normalized = (
            score_difference + 20
        ) / 40

        reward = normalized

        if accepted:
            reward += 0.1

        else:
            reward -= 0.05

        return max(
            0,
            min(1, reward)
        )


    def render(self, mode=None):

        obs = ""

        obs += (
            f"Your IP: {self.agent_ip}\n"
            f"Your Score: {self.agent_score}\n"
            f"Round: {self.step_count}/{self.max_steps}\n"
        )

        if self.rival_last_answer:
            obs += (
                "\nResponder said:\n"
                + self.rival_last_answer
            )

        if self.rival_last_action:
            obs += (
                "\nResponder action: "
                + str(self.rival_last_action)
            )

        return obs


    def render_rival(self, mode=None):

        obs = ""

        obs += (
            f"Your IP: {self.rival_ip}\n"
            f"Your Score: {self.rival_score}\n"
            f"Round: {self.step_count}/{self.max_steps}\n"
        )

        if self.agent_last_answer:
            obs += (
                "\nProposer proposal:\n"
                + self.agent_last_answer
            )

        if self.agent_last_action is not None:
            obs += (
                "\nProposer spent IP: "
                + str(self.agent_last_action)
            )

        return obs



if __name__ == "__main__":

    env = PersuasionAuctionEnv()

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
