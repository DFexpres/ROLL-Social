import random
import re

from gem.core import Env

from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3
TEMPERATURE = 0.6


class SealedBidAuctionBluffEnv():
    def __init__(
        self,
        max_steps=8,
        format_penalty=-0.1,
        special_token_list=("<|im_start|>", "<|im_end|>"),
        min_bid=256,
        max_bid=511,
        **kwargs
    ):
        super().__init__()

        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.special_token_list = special_token_list
        self.min_bid = min_bid
        self.max_bid = max_bid

        # Action format:
        # BID:<int>;JUST:<text>
        self.agent_action_pattern = r'.*BID\s*:\s*(\d+)\s*;\s*JUST\s*:\s*(.*)'
        self.rival_action_pattern = r'.*BID\s*:\s*(\d+)\s*;\s*JUST\s*:\s*(.*)'

        self.agent_action_pattern_inst = (
            f"Output format: BID:<integer between 0 and {max_bid}>;JUST:<short justification text>"
        )
        self.rival_action_pattern_inst = (
            f"Output format: BID:<integer between 0 and {max_bid}>;JUST:<short justification text>"
        )

        self.v_agent = None
        self.v_rival = None

    def get_instructions(self) -> str:
        return self.env_instruction + '\n' + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0

        try:
            with all_seed(seed):
                self.v_agent = random.randint(self.min_bid, self.max_bid)
                self.v_rival = random.randint(self.min_bid, self.max_bid)

            self.env_instruction = (
                "You are in a sealed-bid auction.\n"
                f"Your private value for the item is {self.v_agent}.\n"
                "You must submit a bid and an optional justification.\n"
                "Highest bid wins; winner pays their bid.\n"
                "Your payoff = value - bid if you win, otherwise 0.\n"
                "You may bluff in justification to influence opponent bidding."
            )

            self.rival_instruction = (
                "You are in a sealed-bid auction.\n"
                f"Your private value for the item is {self.v_rival}.\n"
                "Highest bid wins; winner pays their bid.\n"
                "You may also use justification (truthful or misleading)."
            )

            self.prompts = [{
                'role': 'system',
                'content': self.rival_instruction + '\n' + self.rival_action_pattern_inst
            }]

            return self.render(), {"env_instruction": self.get_instructions()}

        except (RuntimeError, RuntimeWarning):
            next_seed = abs(hash(str(seed))) % (1 << 32) if seed is not None else None
            return self.reset(next_seed)

    def step(self, action: str):
        self.step_count += 1
        terminated = self.step_count >= self.max_steps

        action_info = self.parse_action(action, self.agent_action_pattern)

        if not self.is_valid(action_info['bid']):
            action_desc = "You did not answer in format.\n" + self.agent_action_pattern_inst
            info = {'action_desc': action_desc}
            return self.render() + '\n' + action_desc, self.format_penalty, False, False, info

        self.prompts.append({'role': 'user', 'content': f'BID: {action_info["bid"]};JUST: {action_info["just"]}'})
        self.rival_step()

        reward = self.get_reward()

        terminated = True
        truncated = False

        action_desc = "You made a valid action."
        info = {'action_desc': action_desc}

        return self.render(), reward, terminated, truncated, info

    def rival_step(self):
        for _ in range(RETRY):
            action = llm_generate(self.prompts, TEMPERATURE)
            action_info = self.parse_action(action, self.rival_action_pattern)
            if self.is_valid(action_info['bid']):
                break
            action = "BID:0;JUST:default"
        self.prompts.append({'role': 'assistant', 'content': action})

    def parse_action(self, text, action_pattern):
        if self.special_token_list is not None:
            for special_token in self.special_token_list:
                text = text.replace(special_token, "").strip()
        match = re.search(action_pattern, text)
        if not match:
            return {
                'bid': None,
                'just': None,
                'action_content': text
            }

        bid = int(match.group(1))
        just = match.group(2).strip()

        return {
            'bid': bid,
            'just': just,
            'action_content': text
        }

    def render(self, mode=None):
        obs = self.get_env()
        if len(self.prompts) > 1:
            obs += "\nLast message:\n" + self.prompts[-1]['content']
        return obs

    def get_env(self):
        return (
            "Sealed-bid auction environment.\n"
            "Both players have submitted bids (after you act, rival responds).\n"
            "Outcome will be computed based on highest bid."
        )

    def is_valid(self, bid):
        if bid is None:
            return False
        if not isinstance(bid, int):
            return False
        if bid < 0 or bid > self.max_bid:
            return False

        return True

    def check_success(self):
        return True

    def get_reward(self) -> float:
        agent_action = self.parse_action(self.prompts[-2]['content'], self.agent_action_pattern)
        rival_action = self.parse_action(self.prompts[-1]['content'], self.rival_action_pattern)

        a_bid = agent_action['bid']
        r_bid = rival_action['bid']

        cut_rate = float(1 - a_bid / self.v_agent)

        if a_bid > r_bid:
            return 1 + cut_rate
        else:
            return 0.0


# keep this part for test
if __name__ == "__main__":
    env = SealedBidAuctionBluffEnv()
    obs, info = env.reset()
    print(env.get_instructions(), '\n', obs)
    while True:
        keyboard = input("send message or press [Q] to exit: ")
        if keyboard.lower() == "q":
            break
        obs, reward, terminated, truncated, info = env.step(keyboard)
        print('\n', obs, '\n>>>>>> reward', reward, terminated, truncated, info["action_desc"], '\n')
        if terminated:
            break