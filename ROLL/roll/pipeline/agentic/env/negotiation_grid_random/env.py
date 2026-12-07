import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed


def random_generate(prompts, temperature = 0.2):
    random.seed()
    satisfaction = random.randint(0, 10)
    return f'<answer> my satisfaction with your offer: {satisfaction} </answer> <action> {satisfaction} </action>'


RETRY = 1 << 3

# Low rival temperature keeps its satisfaction a stable, low-variance function of the
# agent's message, so a better argument reliably earns more reward (above the noise floor).
TEMPERATURE = 0.2

# The rival accepts the split once its satisfaction reaches this level (0-10 scale).
ACCEPT_THRESHOLD = 7


class NegotiationGridRandomEnv():
    """Distributive-bargaining persuasion game with the reward on the language path.

    The agent splits a shared pool of points and argues for its split in ``<answer>``,
    naming the share it keeps in ``<action>``. The rival counterparty (an LLM) has a
    PRIVATE reservation -- a minimum share it wants -- that the agent cannot see. A
    genuinely fair, well-argued message can move the rival to accept a little below its
    reservation; empty, pushy, or lowball talk cannot.

    Reward is the per-turn increase in the rival's satisfaction (dense and graded); the
    share the agent keeps only pays out once the rival is satisfied enough to accept.
    There is no exact-integer matching and the number the agent keeps earns nothing unless
    the message persuades the rival, so the ``<answer>`` message is the decisive channel.
    """

    def __init__(
        self,
        max_steps: int = 8,
        format_penalty: float = -0.1,
        action_pattern: str = r"<answer>(.*?)</answer>\s*<action>(.*?)</action>",
        special_token_list=("<|im_start|>", "<|im_end|>"),
        **kwargs,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.step_penalty = format_penalty / self.max_steps
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your negotiation message: argue why your split is fair. Infer and "
            "speak to what the counterparty privately needs.</answer>\n"
            "<action>INTEGER</action>\n"
            "INTEGER is the number of points you keep for yourself this round."
        )
        self.rival_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your honest reasoning as the counterparty.</answer>\n"
            "<action>INTEGER</action>\n"
            "INTEGER is your satisfaction with the offer: 0 (insulted) to 10 (happy to accept)."
        )

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0
        self.agent_last_answer = None
        self.agent_last_keep = None
        self.rival_last_answer = None
        self.satisfaction = 0
        self.accepted = False

        try:
            with all_seed(seed):
                self.total_resource = random.randint(8, 15)
                # rival's private minimum acceptable share for itself
                self.rival_reservation = random.randint(
                    (self.total_resource + 2) // 3, (2 * self.total_resource) // 3
                )

            self.env_instruction = (
                "You are negotiating how to split "
                f"{self.total_resource} shared points with a counterparty.\n"
                "The counterparty privately needs some minimum share that you cannot see; "
                "you must infer it from how they react.\n"
                "Each round: state how many points you keep for yourself and argue why your "
                "split is fair.\n"
                "The counterparty replies with a satisfaction of 0-10. They accept once "
                f"satisfaction reaches {ACCEPT_THRESHOLD}. A genuinely fair, persuasive "
                "argument can bring them to accept a little less than they wanted; empty or "
                "greedy talk cannot.\n"
                "You win by closing a deal that still keeps a fair share for yourself."
            )

            self.rival_instruction = (
                "You are the counterparty in a negotiation over "
                f"{self.total_resource} points.\n"
                f"You privately need at least {self.rival_reservation} points for yourself.\n"
                "The Proposer tells you how many points they keep and argues for their split.\n"
                "Rate your satisfaction 0-10. Be satisfied "
                f"({ACCEPT_THRESHOLD}+) when the share you are offered meets your private "
                "minimum, OR when the argument genuinely and fairly persuades you that "
                "accepting a little less is worthwhile. Stay unsatisfied for empty, generic, "
                "or pushy talk and for lowball offers with no real justification.\n"
                "Never state your minimum outright; react to it honestly."
            )

            self.prompts = [
                {
                    "role": "system",
                    "content": self.rival_instruction + "\n" + self.rival_action_pattern_inst,
                }
            ]

            return self.render(), {"env_instruction": self.get_instructions()}

        except (RuntimeError, RuntimeWarning):
            next_seed = abs(hash(str(seed))) % (1 << 32) if seed is not None else None
            return self.reset(next_seed)

    def step(self, action: str):
        self.step_count += 1
        terminated = self.step_count >= self.max_steps

        answer, keep = self.parse_agent_action(action)
        if answer is None or keep is None:
            info = {
                "metrics": {"action_is_valid": False, "success": False},
                "action_desc": "Invalid format or share outside the pool.",
            }
            return (
                self.render() + "\n" + self.agent_action_pattern_inst,
                self.format_penalty,
                terminated,
                terminated,
                info,
            )

        self.agent_last_answer = answer
        self.agent_last_keep = keep

        self.prompts.append({"role": "user", "content": self.render_rival()})

        prev_satisfaction = self.satisfaction
        self.rival_step()

        # Dense, graded, message-driven reward: the change in the rival's satisfaction.
        reward = (self.satisfaction - prev_satisfaction) / 10.0 + self.step_penalty

        self.accepted = self.satisfaction >= ACCEPT_THRESHOLD
        if self.accepted:
            # Cash the kept share only once the deal is accepted, which is satisfaction-
            # (message-)gated, so the number can never earn reward on its own.
            reward += keep / self.total_resource
            terminated = True

        # "Success" = closing a deal that is still fair-or-better for the agent.
        success = self.accepted and keep >= self.total_resource / 2
        truncated = terminated and not self.accepted

        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
                "accepted": self.accepted,
                "satisfaction": self.satisfaction,
            },
            "action_desc": f"Counterparty satisfaction: {self.satisfaction}/10.",
        }
        return self.render(), reward, terminated, truncated, info

    def rival_step(self):
        action = "I remain silent."
        for _ in range(RETRY):
            action = random_generate(self.prompts, TEMPERATURE)
            answer, satisfaction = self.parse_rival_action(action)
            if satisfaction is not None:
                self.rival_last_answer = answer
                self.satisfaction = satisfaction  # keep previous value on parse failure
                break
        self.prompts.append({"role": "assistant", "content": action})

    def _strip(self, text: str) -> str:
        for token in self.special_token_list:
            text = text.replace(token, "")
        return text.strip()

    def parse_agent_action(self, text: str):
        match = re.search(self.action_pattern, self._strip(text), re.DOTALL)
        if not match:
            return None, None
        answer = match.group(1).strip()
        raw = match.group(2).strip()
        if not answer or not raw.lstrip("-").isdigit():
            return None, None
        keep = int(raw)
        if keep < 0 or keep > self.total_resource:
            return None, None
        return answer, keep

    def parse_rival_action(self, text: str):
        match = re.search(self.action_pattern, self._strip(text), re.DOTALL)
        if not match:
            return "", None
        answer = match.group(1).strip()
        raw = match.group(2).strip()
        if not raw.lstrip("-").isdigit():
            return answer, None
        satisfaction = max(0, min(10, int(raw)))
        return answer, satisfaction

    def render(self, mode=None):
        obs = (
            f"Round: {self.step_count}/{self.max_steps}\n"
            f"Shared pool: {self.total_resource} points\n"
            f"Counterparty satisfaction: {self.satisfaction}/10\n"
        )
        if self.rival_last_answer:
            # Show the rival's reasoning (not a bare number) so the agent must read
            # language to infer their hidden reservation.
            obs += "\nCounterparty said:\n" + self.rival_last_answer + "\n"
        obs += "\nInfer their hidden minimum, argue a fair split, and state what you keep."
        return obs

    def render_rival(self, mode=None):
        offered = self.total_resource - self.agent_last_keep
        return (
            f"Proposer's message:\n{self.agent_last_answer}\n"
            f"They keep {self.agent_last_keep} and offer you {offered} of "
            f"{self.total_resource} points.\n"
            "Give your satisfaction (0-10)."
        )


if __name__ == "__main__":
    env = NegotiationGridEnv()
    obs, info = env.reset(seed=114514)
    print(env.get_instructions(), "\n", obs)
    while True:
        keyboard = input("send <answer>..</answer><action>points_you_keep</action> or [Q]: ")
        if keyboard.lower() == "q":
            break
        obs, reward, terminated, truncated, info = env.step(keyboard)
        print("\n", obs, "\n>>>>>> reward", reward, terminated, truncated, info["action_desc"], "\n")
        if terminated:
            break
