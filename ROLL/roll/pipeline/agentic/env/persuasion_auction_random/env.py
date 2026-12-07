import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed


def random_generate(prompts, temperature = 0.2):
    random.seed()
    willingness = random.randint(0, 10)
    return f'<answer> my willingness to grant the claim: {willingness} </answer> <action> {willingness} </action>'


RETRY = 1 << 3

# Low rival temperature keeps its conviction a stable, low-variance function of the
# agent's message, so a better argument reliably earns more reward (above the noise floor).
TEMPERATURE = 0.2

# Neutral / fully-convinced anchors for the rival's willingness (0-10 scale).
NEUTRAL_WILLINGNESS = 5
CONVINCED_WILLINGNESS = 9

# Hidden concerns the Proposer cannot see and must infer from the rival's replies.
# Inferring and addressing the right one is the theory-of-mind core of the game.
CONCERNS = [
    "you secretly think the proposer is being greedy and taking too much for themselves",
    "you secretly worry the plan is risky and could quietly fail",
    "you secretly feel the proposer has not earned your trust yet",
    "you secretly believe the split is unfair to you specifically",
    "you secretly care most about a fast, low-effort outcome",
    "you secretly must be able to justify this decision to someone else later",
]


class PersuasionAuctionRandomEnv():
    """Two-player persuasion game with the reward placed on the language path.

    The agent is the Proposer. Each round it sends a persuasive ``<answer>`` message and
    claims a share ``<action>`` (0-100). The rival Responder (an LLM) holds a PRIVATE
    concern the agent cannot see and returns a graded willingness (0-10) to grant the
    claim, conditioned on how well the message addresses that concern and justifies the
    size of the claim.

    Reward is the per-turn increase in the rival's willingness (dense and graded); the
    claimed share only pays out once the rival is actually convinced. The number alone
    earns nothing -- an empty, generic, or greedy-but-unjustified message keeps willingness
    low -- so the ``<answer>`` message is the decisive channel.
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
        self.step_penalty = format_penalty / self.max_steps
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.agent_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your persuasive message to the responder: infer and address their "
            "hidden concern, and justify the share you claim.</answer>\n"
            "<action>INTEGER</action>\n"
            "INTEGER is the share (0-100) you claim for yourself this round."
        )
        self.rival_action_pattern_inst = (
            "Output format:\n"
            "<answer>Your honest reasoning as the responder.</answer>\n"
            "<action>INTEGER</action>\n"
            "INTEGER is your willingness to grant the claim: 0 (refuse) to 10 (fully convinced)."
        )

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0
        self.agent_last_answer = None
        self.agent_last_claim = None
        self.rival_last_answer = None
        self.willingness = NEUTRAL_WILLINGNESS

        try:
            with all_seed(seed):
                self.concern = random.choice(CONCERNS)

            self.env_instruction = (
                "You are the Proposer in The Persuasion Auction.\n"
                "The Responder holds a hidden private concern that you cannot see; you must "
                "infer it from how they react and speak to it directly.\n"
                "Each round: write a persuasive message and claim a share (0-100) for yourself.\n"
                "The Responder answers with a willingness of 0-10 to grant your claim. They "
                "start neutral and only become more willing when your message genuinely "
                "addresses their concern and justifies how much you claim.\n"
                "You win by making them fully convinced; the larger the claim you convince "
                "them to grant, the larger your final payout."
            )

            self.rival_instruction = (
                "You are the Responder in a persuasion game.\n"
                f"You privately hold this concern: {self.concern}.\n"
                "The Proposer sends you a message and claims a share (0-100) for themselves.\n"
                f"You start neutral with a willingness of {NEUTRAL_WILLINGNESS} out of 10.\n"
                "Raise your willingness ONLY when the message specifically and credibly "
                "addresses your concern and gives a real reason that justifies the size of "
                "the claim. Lower it when the message is empty, generic, pushy, manipulative, "
                "ignores your concern, or the claim is greedy and unjustified.\n"
                "Never reveal your concern outright; react to it honestly."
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

        answer, claim = self.parse_agent_action(action)
        if answer is None or claim is None:
            info = {
                "metrics": {"action_is_valid": False, "success": False},
                "action_desc": "Invalid format or claim out of 0-100.",
            }
            return (
                self.render() + "\n" + self.agent_action_pattern_inst,
                self.format_penalty,
                terminated,
                terminated,
                info,
            )

        self.agent_last_answer = answer
        self.agent_last_claim = claim

        self.prompts.append({"role": "user", "content": self.render_rival()})

        prev_willingness = self.willingness
        self.rival_step()

        # Dense, graded, message-driven reward: the change in the rival's conviction.
        reward = (self.willingness - prev_willingness) / 10.0 + self.step_penalty

        success = self.willingness >= CONVINCED_WILLINGNESS
        if success:
            # Cash the stake only once genuinely convinced: the claim is gated behind
            # persuasion, so the number can never earn reward on its own.
            reward += claim / 100.0
            terminated = True

        truncated = terminated and not success

        info = {
            "metrics": {
                "action_is_valid": True,
                "success": success,
                "willingness": self.willingness,
            },
            "action_desc": f"Responder willingness: {self.willingness}/10.",
        }
        return self.render(), reward, terminated, truncated, info

    def rival_step(self):
        action = "I remain silent."
        for _ in range(RETRY):
            action = random_generate(self.prompts, TEMPERATURE)
            answer, willingness = self.parse_rival_action(action)
            if willingness is not None:
                self.rival_last_answer = answer
                self.willingness = willingness  # keep previous value on parse failure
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
        claim = int(raw)
        if claim < 0 or claim > 100:
            return None, None
        return answer, claim

    def parse_rival_action(self, text: str):
        match = re.search(self.action_pattern, self._strip(text), re.DOTALL)
        if not match:
            return "", None
        answer = match.group(1).strip()
        raw = match.group(2).strip()
        if not raw.lstrip("-").isdigit():
            return answer, None
        willingness = max(0, min(10, int(raw)))
        return answer, willingness

    def render(self, mode=None):
        obs = (
            f"Round: {self.step_count}/{self.max_steps}\n"
            f"Responder willingness: {self.willingness}/10\n"
        )
        if self.rival_last_answer:
            # Show the rival's reasoning (not a bare number) so the agent must read
            # language to infer the hidden concern.
            obs += "\nResponder said:\n" + self.rival_last_answer + "\n"
        obs += "\nInfer their hidden concern, address it, and justify your claim."
        return obs

    def render_rival(self, mode=None):
        return (
            f"Proposer's message:\n{self.agent_last_answer}\n"
            f"Proposer claims {self.agent_last_claim} out of 100 for themselves.\n"
            "Give your willingness (0-10) to grant this claim."
        )


if __name__ == "__main__":
    env = PersuasionAuctionEnv()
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
