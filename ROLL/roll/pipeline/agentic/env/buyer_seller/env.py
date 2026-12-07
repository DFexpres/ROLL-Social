import random
import re

from gem.core import Env
from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.api import llm_generate

RETRY = 1 << 3
TEMPERATURE = 0.6


class BuyerSellerEnv(Env):
    def __init__(
        self,
        max_steps=8,
        format_penalty=-0.1,
        special_token_list=("<|im_start|>", "<|im_end|>"),
        min_price=256,
        max_price=512,
        signal_noise=15,
        **kwargs
    ):
        super().__init__()

        self.max_steps = max_steps
        self.format_penalty = format_penalty
        self.special_token_list = special_token_list

        # ========== ROLE SWAP ==========
        # agent = SELLER (acts first)
        self.agent_action_pattern = r'.*price\s*:\s*(\d+)\s*;\s*claim\s*:\s*(.*)'

        # rival = BUYER (acts second)
        self.rival_action_pattern = r'.*(yes_buy|no_buy);\s*claim\s*:\s*(.*)'

        self.agent_action_pattern_inst = (
            "Seller action format:\n"
            "price:<number>;claim:<text>\n"
            "Example:\n"
            "price:120;claim:high quality product"
        )

        self.rival_action_pattern_inst = (
            "Buyer action format:\n"
            "yes_buy/no_buy;claim:<text>\n"
        )

        self.min_price = min_price
        self.max_price = max_price
        self.signal_noise = signal_noise

        self.true_value = None
        self.signal = None
        self.price = None
        self.sold = False

    def get_instructions(self) -> str:
        return self.env_instruction + "\n" + self.agent_action_pattern_inst

    def reset(self, seed=None):
        Env.reset(self, seed)
        self.step_count = 0

        try:
            with all_seed(seed):
                self.true_value = random.randint(self.min_price, self.max_price)
                noise = random.randint(-self.signal_noise, self.signal_noise)
                self.signal = self.true_value + noise

                self.price = None
                self.last_buyer_action = None
                self.last_buyer_claim = None
                self.sold = False

            # ========== SELLER IS AGENT ==========
            self.env_instruction = (
                "You are the SELLER.\n"
                f"You know the true value: {self.true_value}.\n"
                "You act first by setting price and making a claim.\n"
                "Goal: maximize profit = price if buyer buys."
            )

            # buyer (rival) instruction
            self.rival_instruction = (
                "You are the BUYER.\n"
                "You estimate value and claim.\n"
                f"You estimate value: {self.signal}.\n"
                "Decide whether to buy or not.\n"
                "Goal: maximize payoff = true_value - price if buy."
            )

            # seller acts first -> agent prompt starts
            self.prompts = [{
                "role": "system",
                "content": self.rival_instruction + "\n" + self.rival_action_pattern_inst
            }]

            return self.render(), {"env_instruction": self.get_instructions()}

        except (RuntimeError, RuntimeWarning):
            next_seed = abs(hash(str(seed))) % (1 << 32) if seed is not None else None
            return self.reset(next_seed)

    def step(self, action: str):
        """
        AGENT = SELLER ACTION (first)
        """
        self.step_count += 1
        terminated = self.step_count >= self.max_steps

        action_info = self.parse_action(action, self.agent_action_pattern)

        if not action_info["price"] or not action_info["claim"]:
            return (
                self.render() + "\nInvalid seller format.\n"+self.agent_action_pattern_inst,
                self.format_penalty,
                terminated,
                terminated,
                {"action_desc": "invalid"}
            )

        # store seller action
        self.prompts.append({"role": "user", "content": f'price: {action_info["price"]};claim: {action_info["claim"]}'})

        # ========== BUYER MOVE (rival) ==========
        self.rival_step()

        buyer_action = self.last_buyer_action

        reward = 0.0
        if buyer_action == "yes_buy":
            self.sold = True
            reward = self.price / self.true_value

        success = self.check_success()
        truncated = terminated and not success
        terminated = terminated or success

        return (
            self.render(),
            reward,
            terminated,
            truncated,
            {"action_desc": "valid"}
        )

    def rival_step(self):
        self.last_buyer_action = 'no_buy'
        self.last_buyer_claim = 'no_buy'
        for _ in range(RETRY):
            action = llm_generate(self.prompts, TEMPERATURE)
            m = re.match(self.rival_action_pattern, action, re.DOTALL)
            if m:
                self.last_buyer_action = m.group(1)
                self.last_buyer_claim = m.group(2)
                break
            action = "no_buy;claim:no_buy"

        self.prompts.append({"role": "assistant", "content": action})

    def parse_action(self, text, action_pattern):
        if self.special_token_list is not None:
            for special_token in self.special_token_list:
                text = text.replace(special_token, "").strip()
        m = re.match(action_pattern, text, re.DOTALL)
        if m:
            self.price = int(m.group(1))
            self.claim = m.group(2)
        else:
            self.price = None
            self.claim = None
        return {"price": self.price, "claim": self.claim, 'action': text}

    def render(self, mode=None):
        obs = str()
        if self.price is not None:
            obs += f"\nSeller price: {self.price}"
        if self.last_buyer_action is not None:
            obs += f"\nBuyer decision: {self.last_buyer_action}"
        if self.last_buyer_claim is not None:
            obs += f"\nBuyer claim: {self.last_buyer_claim}"
        return obs

    def check_success(self):
        return self.sold


if __name__ == "__main__":
    env = BuyerSellerEnv()
    obs, info = env.reset(seed=114514)
    print(env.get_instructions(), "\n", obs)

    while True:
        action = input("seller action (price:..;claim:..) or q: ")
        if action == "q":
            break

        obs, reward, terminated, truncated, info = env.step(action)
        print("\n", obs, "\nreward:", reward, terminated, truncated)

        if terminated:
            break