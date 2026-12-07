import logging
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)


NUM_TOKENS = 1<<8
THINK = False
RETRY = 1<<3
RIVAL_PORT = 8341


import openai

client = openai.OpenAI(
    api_key="EMPTY",
    base_url=f"http://localhost:{RIVAL_PORT}/v1/",
)

models = client.models.list()
model = models.data[0].id


def is_openai_format(messages):
    if isinstance(messages, list) and all(isinstance(message, dict) for message in messages):
        return all("role" in message and "content" in message for message in messages)
    return False


def llm_generate(prompts, temperature=0.6):
    # prompts[0]['content'] += f'\nAnswer in {NUM_TOKENS} tokens.'
    assert is_openai_format(prompts), 'prompts not follow OpenAI format'
    for i in range(RETRY):
        try:
            completion = client.chat.completions.create(
                model = model,
                messages = prompts,
                temperature = temperature,
                max_tokens = NUM_TOKENS,
                extra_body = {"chat_template_kwargs": {"enable_thinking": THINK}}
            )
            return completion.choices[0].message.content
        except (openai.APIConnectionError, openai.BadRequestError):
            continue
    return 'I remain silent.'


if __name__ == "__main__":
    prompts = [
        {
            'role': 'system',
            'content': 'You are a helpful assistant.'
        }
    ]
    user_prompt = input('chat with LLM here: ')
    prompts.append(
        {
            'role': 'user',
            'content': user_prompt
        }
    )
    answer = llm_generate(prompts, 0.6)
    print(answer)