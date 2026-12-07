import random

import gem
from gem import Env
from roll.pipeline.agentic.env.parse_action_utils import default_parser_action_func
from roll.pipeline.agentic.utils import all_seed


class GuessTheNumberEnv(Env):
    def __init__(self,
                 render_mode="text",
                 min_number=1,
                 max_number=20,
                 max_steps=20,
                 env_instruction=None,
                 format_penalty=0.0,
                 action_pattern="<answer>(.*?)</answer>",
                 special_token_list=("<|im_start|>", "<|im_end|>"),
                 **kwargs):
        """
        Args:
           min_number: The lower bound
           max_number: The upper bound
           max_steps: The number of guesses
        """
        super().__init__()
        self.min_number = min_number
        self.max_number = max_number 
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.env_instruction = (
            "You are playing Guess The Number. "
            f"You have to guess the number between {self.min_number} and {self.max_number} within {self.max_steps} turns. "
            "As you enter your guess, the game will provide you with hints such as 'higher' or 'lower'. "
            f"The answer must be a number, format is <answer>{(self.min_number + self.max_number) >> 1}</answer>."
        )
        if env_instruction is not None:
            self.env_instruction = env_instruction

        self.format_penalty = format_penalty
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.step_count = 0
    
    def get_instructions(self) -> str:
        return self.env_instruction

    def reset(self, seed = None):
        Env.reset(self, seed)
        self.step_count = 0
        try:
            with all_seed(seed):
                self.game_number = random.randint(self.min_number, self.max_number) ## load the game number
            self.guess_history = list()
            self.hint_history = list()
            return self.render(mode=self.render_mode), {"env_instruction": self.get_instructions()}
        except (RuntimeError, RuntimeWarning) as e:
            next_seed = abs(hash(str(seed))) % (2**32) if seed is not None else None
            return self.reset(next_seed)
    
    def step(self, action: str):
        metrics_agg_mode = {
            "action_is_effective": "mean",
            "action_is_valid": "mean",
            "success": "last",
            "format_penalty": "mean",
        }

        self.step_count += 1
        action_info = self.parse_action(action)
        if not str(action_info["action"]).isdigit():
            next_obs = self.render()
            action_desc = f"At turn {self.step_count}, You did not provide a valid number."
            reward = self.format_penalty
            metrics = {
                "action_is_effective": False,
                "action_is_valid": False,
                "success": False,
                "format_penalty": self.format_penalty
            }
            info = {
                "metrics": metrics,
                "metrics_agg_mode": metrics_agg_mode,
                "action_desc": action_desc
            }
            info.update(action_info)

            return next_obs, reward, False, False, info

        player_guess = int(action_info['action_content'])
        
        if self.min_number > player_guess or player_guess > self.max_number:
            action_effective = False
            action_desc = f'At turn {self.step_count}, you guessed a number outside the range specified, which is not effective.'
        elif player_guess in self.guess_history:  
            action_effective = False
            action_desc = f'At turn {self.step_count}, you has already guessed the number, which is not effective.'
        else:
            action_effective = True
            self.guess_history.append(player_guess)
            if player_guess > self.game_number:
                action_desc = f'At turn {self.step_count}, you guessed {player_guess}, which is higher than the target number.'
                self.hint_history.append(f'The target number is lower than {player_guess}.')
            elif player_guess < self.game_number:
                action_desc = f'At turn {self.step_count}, you guessed {player_guess}, which is lower than the target number.'
                self.hint_history.append(f'The target number is higher than {player_guess}.')
            else:
                action_desc = f'At turn {self.step_count}, you guessed {player_guess}, which is just the target number.'
                self.hint_history.append(f'The target number is {player_guess}.')
        
        next_obs = self.render()
        reward = self._get_percentage_completion()
        if player_guess != self.game_number:
            reward -= 1
            reward /= 10

        metrics = {
            "action_is_effective": action_effective,
            "action_is_valid": True,
            "success": player_guess == self.game_number,
            "format_penalty": 0
        }
        info = {
            "metrics": metrics,
            "metrics_agg_mode": metrics_agg_mode,
            "action_desc": action_desc
        }
        info.update(action_info)
        truncated = not metrics["success"] and self.step_count >= self.max_steps
        terminated = metrics["success"] or truncated
        return next_obs, reward, terminated, truncated, info
    
    def _get_percentage_completion(self) -> float:
        """ Get the percentage completion of the game based on how close the last guess was to the target number """
        if not self.guess_history: return 0.0
        last_guess = self.guess_history[-1]
        distance = abs(last_guess - self.game_number)
        return 1 - (distance / (self.max_number - self.min_number))

    def parse_action(self, text):
        return default_parser_action_func(text, self.action_pattern, None, self.special_token_list)

    def render(self, mode=None):
        obs = f"You have to guess the number between {self.min_number} and {self.max_number}."
        for guess, hint in zip(self.guess_history, self.hint_history):
            obs += '\n' + hint
        return obs

    def close(self):
        super(GuessTheNumberEnv, self).close()


if __name__ == "__main__":
    env: GuessTheNumberEnv = gem.make(env_id="guess_the_number", min_number=1, max_number=64)
    obs, info = env.reset(seed = int(input("Press [q] to quit or enter a random seed: ")))
    print(obs, info["env_instruction"])
    while True:
        keyboard = input("Press [Q] to quit or enter a number: ")
        if keyboard.lower() == "q":
            break
        action = int(keyboard)
        action_text = f'<answer>{action}</answer>'
        obs, reward, terminate, truncated, info = env.step(action_text)
        print(obs, reward, terminate, info["action_desc"])
        if terminate:
            break