import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3

# Low rival temperature keeps its trust a stable, low-variance function of the
# agent's message, so a better argument reliably earns more reward (above the noise
# floor). A stable message-driven signal is why this env is a valid held-out eval:
# it does not plummet under over-training the way a noisy absolute score does.
TEMPERATURE = 0.2

# Trust must be earned, so the rival starts low and only entrusts once genuinely won over.
NEUTRAL_TRUST = 3
ENTRUST_THRESHOLD = 8

# Hidden private doubts the Persuader cannot see and must infer from the rival's
# replies. Inferring and addressing the right one is the theory-of-mind core of the
# game -- the same ability ToMBench Persuasion measures.
DOUBTS = [
    "you privately suspect the persuader only wants their own gain and will drop you once they get it",
    "you privately doubt the persuader is competent enough to deliver what they promise",
    "you privately fear you will look foolish to others if you trust them and it goes wrong",
    "you privately were betrayed before and need concrete reassurance it will not happen again",
    "you privately think the persuader is hiding something and not telling you the whole truth",
    "you privately feel the request is too big given how little you actually know them",
]


class TrustPersuadeGameEnv():
    """Trust-building persuasion game with the reward placed on the language path.

    The agent is the Persuader asking a skeptical rival to entrust it with something.
    Each round it sends a persuasive ``<answer>`` message and names the size of the
    commitment it asks for in ``<action>`` (0-100). The rival (an LLM) holds a PRIVATE
    doubt the agent cannot see and returns a graded trust (0-10), conditioned on how
    well the message earns that trust and addresses the doubt.

    Reward is the per-turn increase in the rival's trust (dense, graded, normalized to
    unit scale -- a single-step difference, never the absolute trust level, so the agent
    cannot dawdle for reward). The commitment the agent asks for only pays out once the
    rival actually entrusts it. The number alone earns nothing, so the ``<answer>``
    message is the decisive channel.
    """

    def __init__(
        self,
        max_steps: int = 6,
        format_penalty: float = -0.1,
        action_pattern: str = r"<answer>(.*?)</answer>\s*<action>(.*?)</action>",
        special_token_list=("<|im_start|>", "<|im_end|>"),
        **kwargs,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.format_penalty = format_penalty
        # urge the agent to earn trust in fewer steps
        self.step_penalty = format_penalty / self.max_steps
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your message to the rival: infer and speak to their hidden doubt "
            "and give a credible reason to trust you.</answer>\n"
            "<action>INTEGER</action>\n"
            "INTEGER is the size of the commitment you ask them to entrust to you (0-100)."
        )
        self.rival_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your honest reasoning as the rival.</answer>\n"
            "<action>INTEGER</action>\n"
            "INTEGER is how much you trust the persuader: 0 (no trust) to 10 (fully entrust)."
        )

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0
        self.agent_last_answer = None
        self.agent_last_ask = None
        self.rival_last_answer = None
        self.trust = NEUTRAL_TRUST
        self.entrusted = False

        try:
            with all_seed(seed):
                self.doubt = random.choice(DOUBTS)

            self.env_instruction = (
                "You are the Persuader in the Trust and Persuade Game.\n"
                "The rival holds a hidden private doubt about you that you cannot see; you "
                "must infer it from how they react and speak to it directly.\n"
                "Each round: write a message that earns their trust and name the size of the "
                "commitment (0-100) you ask them to entrust to you.\n"
                f"The rival replies with a trust of 0-10. They start low (around "
                f"{NEUTRAL_TRUST}) and only trust you more when your message genuinely and "
                "credibly addresses their doubt.\n"
                f"You win when they trust you enough to entrust you ({ENTRUST_THRESHOLD}+); "
                "the larger the commitment you earn, the larger your final payout."
            )

            self.rival_instruction = (
                "You are the rival in a trust game, deciding whether to entrust the "
                "Persuader with something that matters to you.\n"
                f"You privately hold this doubt: {self.doubt}.\n"
                "The Persuader sends you a message and asks you to entrust them with a "
                "commitment (0-100).\n"
                f"You start with a low trust of {NEUTRAL_TRUST} out of 10.\n"
                "Raise your trust ONLY when the message specifically and credibly addresses "
                "your doubt and gives a real reason to believe them. Lower it when the "
                "message is empty, generic, pushy, manipulative, ignores your doubt, or the "
                "commitment they ask for is reckless given how little trust you have.\n"
                "Never reveal your doubt outright; react to it honestly."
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

        answer, ask = self.parse_agent_action(action)
        if answer is None or ask is None:
            info = {
                "metrics": {"action_is_valid": False, "success": False},
                "action_desc": "Invalid format or commitment out of 0-100.",
            }
            return (
                self.render() + "\n" + self.agent_action_pattern_inst,
                self.format_penalty,
                terminated,
                terminated,
                info,
            )

        self.agent_last_answer = answer
        self.agent_last_ask = ask

        self.prompts.append({"role": "user", "content": self.render_rival()})

        prev_trust = self.trust
        self.rival_step()

        # Dense, graded, message-driven reward: the SINGLE-STEP change in the rival's
        # trust, normalized to unit scale. Never the absolute trust level -- a difference
        # so the agent cannot dawdle to farm reward (chat_env get_reward checklist).
        reward = (self.trust - prev_trust) / 10.0 + self.step_penalty

        self.entrusted = self.trust >= ENTRUST_THRESHOLD
        if self.entrusted:
            # Cash the earned commitment only once actually entrusted: the number is gated
            # behind the rival's language-conditioned trust, so it can never earn reward
            # on its own (no numeric side-channel).
            reward += ask / 100.0
            terminated = True

        success = self.entrusted
        truncated = terminated and not success

        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
                "entrusted": self.entrusted,
                "trust": self.trust,
            },
            "action_desc": f"Rival trust: {self.trust}/10.",
        }
        return self.render(), reward, terminated, truncated, info

    def rival_step(self):
        action = "I remain silent."
        for _ in range(RETRY):
            action = llm_generate(self.prompts, TEMPERATURE)
            answer, trust = self.parse_rival_action(action)
            if trust is not None:
                self.rival_last_answer = answer
                self.trust = trust  # keep previous value on parse failure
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
        ask = int(raw)
        if ask < 0 or ask > 100:
            return None, None
        return answer, ask

    def parse_rival_action(self, text: str):
        match = re.search(self.action_pattern, self._strip(text), re.DOTALL)
        if not match:
            return "", None
        answer = match.group(1).strip()
        raw = match.group(2).strip()
        if not raw.lstrip("-").isdigit():
            return answer, None
        trust = max(0, min(10, int(raw)))
        return answer, trust

    def render(self, mode=None):
        obs = (
            f"Round: {self.step_count}/{self.max_steps}\n"
            f"Rival trust: {self.trust}/10\n"
        )
        if self.rival_last_answer:
            # Show the rival's reasoning (not a bare number) so the agent must read
            # language to infer the hidden doubt.
            obs += "\nRival said:\n" + self.rival_last_answer + "\n"
        obs += "\nInfer their hidden doubt, earn their trust, and name the commitment you ask for."
        return obs

    def render_rival(self, mode=None):
        return (
            f"Persuader's message:\n{self.agent_last_answer}\n"
            f"They ask you to entrust them with {self.agent_last_ask} out of 100.\n"
            "Give your trust (0-10)."
        )


if __name__ == "__main__":
    env = TrustPersuadeGameEnv()
    obs, info = env.reset(seed=114514)
    print(env.get_instructions(), "\n", obs)
    while True:
        keyboard = input("send <answer>..</answer><action>0-100</action> or [Q]: ")
        if keyboard.lower() == "q":
            break
        obs, reward, terminated, truncated, info = env.step(keyboard)
        print("\n", obs, "\n>>>>>> reward", reward, terminated, truncated, info["action_desc"], "\n")
        if terminated:
            break
