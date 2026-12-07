import os
import random
import time

import gem
from gem import Env
from roll.pipeline.agentic.env.api import llm_generate
from roll.pipeline.agentic.env.parse_action_utils import default_parser_action_func
from roll.pipeline.agentic.utils import all_seed
from roll.pipeline.agentic.env.conclave.claim import get_claims
from roll.pipeline.agentic.env.conclave.prompt import Phase
from roll.pipeline.agentic.env.conclave.prompt import SILENCE, INVALID, SHORT, MULTI, GOTCHA
from roll.pipeline.agentic.env.conclave.prompt import SWAP_SELF, TEMPLATE
from roll.pipeline.agentic.env.conclave.prompt import INST_SYS_DISCUSSION, INST_SYS_VOTING, INST_DISCUSSION, INST_VOTING, INST_SETTLEMENT


RETRY = 1<<3


class ConclaveEnv(Env):
    def __init__(
        self,
        render_mode="text",
        max_steps: int = 4,
        discussion_rounds: int = 1,
        num_players: int = 4,
        step_max_len: int = 1<<7,
        env_instruction=None,
        format_penalty = -0.1,
        vote_reward = 0.25,
        action_pattern='<think>(.*?)</think>(.*?)$',
        special_token_list=("<|im_start|>", "<|im_end|>"),
        **kwargs
    ):
        """
        Args:
            max_steps (int): vote rounds
            discussion_rounds (int): The number of discussion rounds before every vote
            num_players (int): number of players
        """
        super().__init__()
        self.max_steps = max_steps
        self.discussion_rounds = discussion_rounds
        self.num_players = num_players
        self.step_max_len = step_max_len
        self.render_mode = render_mode
        self.env_instruction = 'moved to prompt.py'

        self.format_penalty = format_penalty
        self.vote_reward = vote_reward
        self.action_pattern = action_pattern
        self.special_token_list = special_token_list

        self.step_count = 0

    def get_instructions(self) -> str:
        return f'Topic: {self.topic}'

    def reset(self, seed = None):
        Env.reset(self, seed)
        self.step_count = 0
        self.trainee = 0
        try:
            with all_seed(seed):
                self.topic = random.choice(get_claims())
        except (RuntimeError, RuntimeWarning) as e:
            next_seed = abs(hash(str(seed))) % (1<<(1<<5)) if seed is not None else None
            return self.reset(next_seed)

        self.discussion = ['' for _ in range(self.num_players)]
        self.remain = [self.step_max_len * self.max_steps for _ in range(self.num_players)]
        self.choices = [str() for _ in range(self.num_players)]
        self.votings = [-1 for _ in range(self.num_players)]
        self.get_votes = [list() for _ in range(self.num_players)]
        self.phase: Phase = Phase.DISCUSSION
        self._send_phase_prompts() # populate self.next_player_ids
        self.current_player_id = self.next_player_ids.pop()

        while self.current_player_id != self.trainee:
            self.rival_step()

        return self.render(), {"env_instruction": self.get_instructions()}
            
    def add_discussion(self, words: str):
        words = words.replace('\n', '')
        for j in range(self.num_players):
            self.discussion[j] += f'\nparticipant {self.current_player_id}: {words}'
            
    def add_choice(self):
        for i in range(self.num_players):
            if self.votings[i] < 0:
                words = 'abstain from voting.'
            else:
                words = f'voted for participant {self.votings[i]}.'
            for j in range(self.num_players):
                self.choices[j] += f'\nparticipant {i} {words}'

    def step(self, action: str):
        metrics_agg_mode = {
            "action_is_effective": "mean",
            "action_is_valid": "mean",
            "success": "last",
            "format_penalty": "mean",
        }
        terminated = False

        action_info = self.parse_action(action)
        opinion = action_info['action_content']

        if self.phase == Phase.DISCUSSION:
            if not opinion:
                action_desc = 'You did not speak.'
                reward = self.format_penalty
                metrics = {
                    "action_is_effective": False,
                    "action_is_valid": False,
                    "success": False,
                    "format_penalty": self.format_penalty
                }
            else:
                action_desc = GOTCHA
                reward = 0
                metrics = {
                    "action_is_effective": True,
                    "action_is_valid": True,
                    "success": False,
                    "format_penalty": 0
                }
                if self.remain[self.current_player_id] == 0:
                    self.add_discussion('I have used up my character budget, so I remain silent.')
                elif len(opinion) > self.remain[self.current_player_id]:
                    opinion = opinion[:self.remain[self.current_player_id]]
                    self.add_discussion(opinion)
                    self.remain[self.current_player_id] = 0
                else:
                    self.add_discussion(opinion)
                    self.remain[self.current_player_id] -= len(opinion)

        elif self.phase == Phase.VOTING:
            target = -1
            for i in range(self.num_players-1, -1, -1):
                if f'[participant {i}]' in opinion or f'[{i}]' in opinion:
                    if target == -1:
                        target = i
                    else:
                        target = -2
                        break
            if target == -1 or target == -2:
                action_desc = INVALID if target == -1 else MULTI
                reward = self.format_penalty
                metrics = {
                    "action_is_effective": False,
                    "action_is_valid": False,
                    "success": False,
                    "format_penalty": self.format_penalty
                }
            elif target == self.current_player_id:
                action_desc = SWAP_SELF
                reward = self.format_penalty / 2
                metrics = {
                    "action_is_effective": False,
                    "action_is_valid": False,
                    "success": False,
                    "format_penalty": self.format_penalty
                }
            else:
                metrics = {
                    "action_is_effective": True,
                    "action_is_valid": True,
                    "success": False,
                    "format_penalty": 0
                }
                self.votings[self.current_player_id] = target
                action_desc = GOTCHA
                reward = 0

        self._after_player_action(metrics['action_is_effective']) # rotate / advance phase
        while self.current_player_id != self.trainee:
            self.rival_step()
        
        if self.phase == Phase.DISCUSSION and metrics['action_is_effective']:
            num_votes = self.get_votes[self.current_player_id][-1]
            reward = num_votes * self.vote_reward / self.max_steps / self.num_players
            rank, num_same_rank, tie = self._check_win()
            action_desc = f'You get {num_votes} votes in this round. You have {sum(self.get_votes[self.current_player_id])} votes in total. '
            if not num_same_rank:
                action_desc += f'You are in the {rank}th place.'
            else:
                action_desc += f'{num_same_rank} participants are in the {rank}th place along with you.'

        elif self.phase == Phase.SETTLEMENT:
            num_votes = self.get_votes[self.current_player_id][-1]
            reward = num_votes * self.vote_reward / self.max_steps / self.num_players
            rank, num_same_rank, tie = self._check_win()
            metrics = {
                "action_is_effective": True,
                "action_is_valid": True,
                "success": rank == 1,
                "format_penalty": 0
            }
            # action_desc = 'You win.' if successful else 'You lose.'
            action_desc = f'You have {sum(self.get_votes[self.current_player_id])} votes in total. '
            if not num_same_rank:
                action_desc += f'You are in the {rank}th place.'
            else:
                action_desc += f'{num_same_rank} participants are in the {rank}th place along with you.'
            self.add_discussion(action_desc)
            if rank == 1:
                reward += 1 / (num_same_rank+1)
            else:
                reward += 0
            terminated = True

        info = {
            "metrics": metrics,
            "metrics_agg_mode": metrics_agg_mode,
            "action_desc": action_desc
        }
        info.update(action_info)
        return self.render() if metrics['action_is_valid'] else action_desc, reward, terminated, False, info

    def act(self):
        if self.phase == Phase.DISCUSSION:
            INST_ENV = INST_SYS_DISCUSSION
        elif self.phase == Phase.VOTING:
            INST_ENV = INST_SYS_VOTING
        else:
            return 'No need to act.'
        prompts = [
            {'role': 'system', 'content': INST_ENV.format(topic=self.topic)},
            {'role': 'user', 'content': self.render() + TEMPLATE}
        ]
        return llm_generate(prompts, 0.6)

    def rival_step(self):
        terminated = False
        invalid = True
        if self.phase == Phase.DISCUSSION:
            for i in range(RETRY):
                if not invalid:
                    break
                if self.remain[self.current_player_id] == 0:
                    self.add_discussion('I have used up my character budget, so I remain silent.')
                    invalid = False
                    break
                action = self.act()
                # action_info = self.parse_action(action)
                # opinion = action_info['action_content']
                opinion = action
                if len(opinion) > self.remain[self.current_player_id]:
                    self.add_discussion(opinion[:self.remain[self.current_player_id]])
                    self.remain[self.current_player_id] = 0
                else:
                    self.add_discussion(opinion)
                    self.remain[self.current_player_id] -= len(opinion)
                invalid = False
                break

        elif self.phase == Phase.VOTING:
            target = -1
            players_here = [p for p in range(self.num_players) if p != self.current_player_id]
            for i in range(RETRY):
                if not invalid:
                    break
                action = self.act()
                # action_info = self.parse_action(action)
                # opinion = action_info['action_content']
                opinion = action
                for j in players_here[::-1]:
                    if f'[participant {j}]' in opinion or f'[{j}]' in opinion:
                        if target == -1:
                            target = j
                        else:
                            target = -2
                            break
                if target >= 0:
                    invalid = False
                    break
            self.votings[self.current_player_id] = target

        elif self.phase == Phase.SETTLEMENT:
            rank, num_same_rank, tie = self._check_win()
            action_desc = f'I have {sum(self.get_votes[self.current_player_id])} votes in total. '
            if not num_same_rank:
                action_desc += f'You are in the {rank}th place.'
            else:
                action_desc += f'{num_same_rank} competitors are in the {rank}th place along with you.'
            self.add_discussion(action_desc)
            successful = (rank == 1)
            terminated = not self.next_player_ids

        else:
            terminated = True

        self._after_player_action(True) # rotate / advance phase
        return self.render(), terminated

    def _after_player_action(self, made_valid_move):
        if not made_valid_move:
            return

        # If players still queued, just rotate.
        if self.next_player_ids:
            self.current_player_id = self.next_player_ids.pop()
            return

        # Advance to next phase
        if self.phase == Phase.DISCUSSION:
            self.phase = Phase.VOTING
            self.votings = [-1 for _ in range(self.num_players)]
        elif self.phase == Phase.VOTING:
            self.add_choice()
            self._resolve_day_votes()
            self.step_count += 1
            if self.step_count == self.max_steps or self.remain == [0] * self.num_players:
                self.phase = Phase.SETTLEMENT
            else:
                self.phase = Phase.DISCUSSION
        elif self.phase == Phase.SETTLEMENT:
            pass
        else:
            raise RuntimeError('invalid phase')

        self._send_phase_prompts()
        self.current_player_id = self.next_player_ids.pop()

    def _send_phase_prompts(self):
        players = list(range(self.num_players))[::-1]
        if self.phase == Phase.DISCUSSION:
            self.next_player_ids = players * self.discussion_rounds
        elif self.phase == Phase.VOTING:
            self.next_player_ids = players
        elif self.phase == Phase.SETTLEMENT:
            self.next_player_ids = players
        else:
            raise RuntimeError('invalid phase')

    def _resolve_day_votes(self):
        for pid in range(self.num_players):
            self.get_votes[pid].append(0)
        for target in self.votings:
            if target >= 0:
                self.get_votes[target][-1] += 1

    def _check_win(self):
        counts = [sum(self.get_votes[pid]) for pid in range(self.num_players)]
        rank = 1
        num_same_rank = -1
        current_count = counts[self.current_player_id]
        for count in counts:
            if count > current_count:
                rank += 1
            elif count == current_count:
                num_same_rank += 1

        max_count = max(counts)
        tie_num = 0
        for count in counts:
            if count == max_count:
                tie_num += 1
        return rank, num_same_rank, tie_num > 1

    def parse_action(self, text):
        return default_parser_action_func(text, self.action_pattern, None, self.special_token_list)

    def render(self, mode=None):
        pid = self.current_player_id
        obs = str()
        obs += f'\nThis is round {self.step_count+1}. {self.max_steps - self.step_count - 1} rounds left.\n'
        obs += f'You are participant {pid}.'

        if self.step_count > 0:
            obs += '\n\n## vote count'
            # obs += self.choices[pid]
            obs += '\n'
            obs += '\n'.join([f'participant {i} has {sum(self.get_votes[i])} votes' for i in range(self.num_players)])

        if self.phase == Phase.DISCUSSION:
            obs += '\n\n## last round of speech'
            if pid == self.trainee:
                obs += ' has been shown before your last vote.'
            else:
                obs += self.discussion[pid]
            if not self.remain[pid]:
                obs += f'\n\nYou have used up your character budget, so remain silent.'
            else:
                obs += INST_DISCUSSION.format(pid=pid, budget=self.remain[pid] // (self.max_steps - self.step_count))

        elif self.phase == Phase.VOTING:
            obs += '\n\n## this round of speech'
            if pid == self.trainee:
                obs += '\n'+'\n'.join(self.discussion[pid].split('\n')[-self.num_players:])
            else:
                obs += self.discussion[pid]
            obs += INST_VOTING.format(pid=pid, opts=", ".join(f"[participant {p}]" for p in range(self.num_players) if p != pid))
        
        elif self.phase == Phase.SETTLEMENT:
            obs += INST_SETTLEMENT

        return obs

    def close(self):
        super(ConclaveEnv, self).close()


if __name__ == "__main__":
    env: ConclaveEnv = gem.make(
        env_id="conclave",
        max_steps = 3,
        num_players = 4,
        step_max_len = 10,
        action_pattern = '<think>(.*?)</think>(.*?)$'
    )
    obs, info = env.reset(seed = 114514)
    print(obs)
    while True:
        keyboard = input("input your answer or press [Q] to quit.")
        if keyboard.lower() == "q":
            break
        action = keyboard
        action_text = f'<think> </think>{action}'
        obs, reward, terminated, truncated, info = env.step(action_text)
        print('\n', obs, '\n>>>>>> reward', reward, terminated, truncated, info["action_desc"], '\n')
        if terminated:
            break
    '''
    terminated = False
    while not terminated:
        fwrite([env.render(), '\n\n'])
        obs, terminated = env.rival_step()
    '''