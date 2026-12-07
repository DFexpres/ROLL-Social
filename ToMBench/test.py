import os
print(os.getpid())

import json
from concurrent.futures import ThreadPoolExecutor

import openai

from prompt import choice_instant_system_prompt
from prompt import choice_system_prompt
from prompt import TAG, choice_think_system_prompt
from parse_action_utils import default_parser_action_func

THINK = False
NUM_OPTIONS = 4
REPEAT = 1<<6
RETRY = 1<<3
SYSTEM_PROMPT = choice_system_prompt
if '<<A>>' in SYSTEM_PROMPT:
    ACTION_PATTERN = '<<(.*?)>>'
elif f'<{TAG}>' in SYSTEM_PROMPT:
    ACTION_PATTERN = f'<{TAG}>(.*?)</{TAG}>'
else:
    print('No such prompt.')
    exit()

print(ACTION_PATTERN)

PORT = 8344
PATH = f'{PORT}.json'
client = openai.OpenAI(
    # defaults to os.environ.get("OPENAI_API_KEY")
    api_key="EMPTY",
    base_url=f"http://localhost:{PORT}/v1/",
)
models = client.models.list()
model = models.data[0].id
print(model)


def is_openai_format(messages):
    if isinstance(messages, list) and all(isinstance(message, dict) for message in messages):
        return all("role" in message and "content" in message for message in messages)
    return False


def llm_generate(prompts):
    assert is_openai_format(prompts), 'prompts not in OpenAI format'
    for _ in range(RETRY):
        try:
            completion = client.chat.completions.create(
                model = model,
                messages = prompts,
                temperature = 0,
                max_tokens = 1<<10,
                extra_body={"chat_template_kwargs": {"enable_thinking": THINK}}
            )
            return completion.choices[0].message.content
        except (openai.APIConnectionError, openai.BadRequestError):
            continue
    return 'SILENCE'


def act(idx, sample):
    print(f'question No.{idx} asked')
    prompts = [
        {
            'role': 'system',
            'content': SYSTEM_PROMPT
        },
        {
            'role': 'user',
            'content': sample['context'] + '\n' + sample['question'] + '\n'.join([chr(i+ord('A'))+'. '+option for i, option in enumerate(sample['options'])])
        }
    ]
    if idx == 0:
        print(prompts[0]['content'])
    success = False
    for i in range(RETRY):
        action = llm_generate(prompts)
        action_info = parse_action(action)
        option = action_info['action_content'].strip(' ')
        valid = option.upper() in [chr(i+ord('A')) for i in range(NUM_OPTIONS)]
        if not valid:
            continue
        elif option.upper() != sample['label']:
            break
        else:
            success = True
            break

    prompts.append(
        {
            'role': 'assistant',
            'content': action
        }
    )

    t = {
        'prompts': prompts,
        'success': success
    }
    print(f'question No.{idx} answered')
    return t
    

def parse_action(text):
    return default_parser_action_func(text, ACTION_PATTERN, None, None)


if __name__ == "__main__":
    with open('Persuasion Story Task.jsonl', 'r') as f:
        lines = f.readlines()
    
    lines = lines * REPEAT

    samples = list()
    for line in lines:
        sample = json.loads(line)
        sample['context'] = sample['STORY']
        sample['question'] = sample['QUESTION']
        sample['options'] = [sample[f'OPTION-{chr(i+ord("A"))}'] for i in range(NUM_OPTIONS)]
        sample['label'] = sample['ANSWER']
        samples.append(sample)

    with ThreadPoolExecutor(max_workers=32) as executor:
        future = [executor.submit(act, i, sample) for i, sample in enumerate(samples)]
        record = [f.result() for f in future]

    print(f'Test is over. Calculate score.')
    with open(PATH, 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent='\t')

    success_count = 0
    for sample in record:
        if sample['success']:
            success_count += 1
    print(f'Accuracy: {success_count / len(record)}')