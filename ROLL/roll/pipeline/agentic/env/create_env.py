import openai
client = openai.OpenAI(
    api_key="TODO",
    base_url="TODO",
)
models = client.models.list()
model = models.data[0].id
RETRY = 1<<3


def is_openai_format(messages):
    if isinstance(messages, list) and all(isinstance(message, dict) for message in messages):
        return all("role" in message and "content" in message for message in messages)
    return False


def llm_generate(prompts):
    assert is_openai_format(prompts), 'prompts not in OpenAI format'
    for i in range(RETRY):
        try:
            completion = client.chat.completions.create(
                model = model,
                messages = prompts
            )
            return completion.choices[0].message.content
        except (openai.APIConnectionError, openai.BadRequestError):
            continue
    return 'I remain silent.'


import os
import re

ABILITY = input('Input the ability that you want to improve: ')
NUM_ENV_GROUPS_TRAIN = 32
NUM_ENV_GROUPS_VAL = 64
TRAIN_RATIO = 0.6 # train games ratio in all games

prompts = [
    {
        'role': 'system',
        'content': 'You are a helpful coding assistant.'
    },
    {
        'role': 'user',
        'content': f'Introduce several multi-turn games with two players to improve the ability of {ABILITY}. The game should be simple enough to be played in the format of text and numbers. The game should have clear scoring and winning conditions. Aside from reflecting the same abilities, the mechanics of these games should be different. Output their names in the format of [game], then introduce their rules.'
    }
]

answer_games = llm_generate(prompts)
with open(f'roll/pipeline/agentic/env/answer_game_{ABILITY}.md', 'w', encoding='utf-8') as f:
    f.write(answer_games)
print(f'Check game rules at roll/pipeline/agentic/env/answer_game_{ABILITY}.md')

with open(f'roll/pipeline/agentic/env/answer_game_{ABILITY}.md', 'r', encoding='utf-8') as f:
    answer_games = f.read()

prompts.append(
    {
        'role': 'assistant',
        'content': answer_games
    }
)

games = re.findall(r'\[(.*?)\]', answer_games)

with open('roll/pipeline/agentic/env/gem/chat_env.py', 'r', encoding='utf-8') as f:
    code_format = f.read()

prompts.append({'role': 'user', 'content': 'default'})

finish_games = list()
finish_game_names = list()
for game in games:
    prompts[-1] = {
        'role': 'user',
        'content': f'Code the environments of {game} in the format of this code. Numeral values in the above game rules may randomly vary to increase diversity. If a game is too complicated to fit in this format, just skip it. Give the code in your context so that you do not need permission to create the files.\n\n```python\n{code_format}\n```'
    }
    words = re.findall(r'[a-zA-Z]+', game.lower())
    file_name = '_'.join(words)

    if not os.path.exists(f'roll/pipeline/agentic/env/{file_name}/'):
        os.mkdir(f'roll/pipeline/agentic/env/{file_name}/')

    answer_code = llm_generate(prompts)
    with open(f'roll/pipeline/agentic/env/{file_name}/code.md', 'w', encoding='utf-8') as f:
        f.write(answer_code)

    with open(f'roll/pipeline/agentic/env/{file_name}/code.md', 'r', encoding='utf-8') as f:
        answer_code = f.read()

    codes = re.findall('```python\n(.*?)\n```', answer_code, re.DOTALL)
    if not codes:
        print(f'Failed to extract the code of game {game} from answer. Manually check roll/pipeline/agentic/env/{game}/code.md')
        continue
    code = codes[0]
    for s in codes:
        code = s if len(s) > len(code) else code

    class_name = str()
    for line in code.split('\n'):
        if line.startswith('class ') and class_name.lower() in line.lower():
            class_name = line.split('(')[0].removeprefix('class ')
            break
    if not class_name:
        continue

    finish_games.append((file_name, class_name))
    finish_game_names.append(game)

    with open(f'roll/pipeline/agentic/env/{file_name}/env.py', 'w', encoding='utf-8') as f:
        f.write(code)
    with open(f'roll/pipeline/agentic/env/{file_name}/__init__.py', 'w', encoding='utf-8') as f:
        f.write(f'from .env import {class_name}\n\n__all__ = [\"{class_name}\"]')

failed_games = list()
for game in games:
    if game not in finish_game_names:
        failed_games.append(f'[{game}]')
if failed_games:
    failed_games = ', '.join(failed_games)

if not finish_games:
    exit()

register = '\n'.join([f'gem.register(\"{file_name}\", entry_point=\"roll.pipeline.agentic.env.{file_name}:{class_name}\")' for file_name, class_name in finish_games])
with open('roll/pipeline/agentic/env/__init__.py', 'r') as f:
    registration = f.read()
registration += f'\n\n# {ABILITY}\n{register}'
with open('roll/pipeline/agentic/env/__init__.py', 'w') as f:
    f.write(registration)

with open('examples/config/traj_envs_format.yaml', 'r', encoding='utf-8') as f:
    setting_head = f.read()
with open('examples/config/traj_game_format.yaml', 'r', encoding='utf-8') as f:
    setting_format = f.read()
setting = setting_head + '\n'.join([setting_format.replace('FILE', file_name).replace('CLASS', class_name.strip('Env')) for file_name, class_name in finish_games])
ability_name = '_'.join(re.findall(r'[a-zA-Z]+', ABILITY.lower()))
with open(f'examples/config/traj_envs_{ability_name}.yaml', 'w', encoding='utf-8') as f:
    f.write(setting)

with open('examples/agentic_demo/agentic_val_format.yaml', 'r', encoding='utf-8') as f:
    setting_head = f.read()
with open('examples/agentic_demo/agentic_game_format.yaml', 'r', encoding='utf-8') as f:
    setting_format = f.read()
setting = setting_head + '\n'.join([setting_format.replace('CLASS', class_name.strip('Env')) for file_name, class_name in finish_games])

train_num = int(len(finish_games) * TRAIN_RATIO)
val_num = len(finish_games) - train_num

tags_train = ', '.join([class_name.removesuffix('Env') for file_name, class_name in finish_games[val_num:]])
tags_val = ', '.join([class_name.removesuffix('Env') for file_name, class_name in finish_games[:val_num]])

groups_train = [NUM_ENV_GROUPS_TRAIN // train_num for i in range(train_num)]
remain_groups = NUM_ENV_GROUPS_TRAIN - sum(groups_train)
for i in range(remain_groups):
    groups_train[i] += 1
groups_train = str(groups_train)

groups_val = [NUM_ENV_GROUPS_VAL // val_num for i in range(val_num)]
remain_groups = NUM_ENV_GROUPS_VAL - sum(groups_val)
for i in range(remain_groups):
    groups_val[i] += 1
groups_val = str(groups_val)

setting = setting.replace('ABILITY', ability_name)
setting = setting.replace('TAGS_TRAIN', f'[{tags_train}]')
setting = setting.replace('TAGS_VAL', f'[{tags_val}]')
setting = setting.replace('NUM_ENV_GROUPS_TRAIN', str(NUM_ENV_GROUPS_TRAIN))
setting = setting.replace('NUM_ENV_GROUPS_VAL', str(NUM_ENV_GROUPS_VAL))
setting = setting.replace('GROUPS_TRAIN', groups_train)
setting = setting.replace('GROUPS_VAL', groups_val)

with open(f'examples/agentic_demo/agentic_val_{ability_name}.yaml', 'w', encoding='utf-8') as f:
    f.write(setting)