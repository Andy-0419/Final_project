from openai import OpenAI
from dialogue_policy.config.prompt import (
    EMPATHY_PROMPT,
    ASK_OPEN_PROMPT,
    DEEP_LISTEN_PROMPT,
    VALIDATE_PROMPT,
    REFRAME_PROMPT,
    LIGHT_JOKE_PROMPT
)

client = OpenAI(api_key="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")

ACTION_PROMPTS = {
    "empathy": EMPATHY_PROMPT,
    "ask_open": ASK_OPEN_PROMPT,
    "deep_listen": DEEP_LISTEN_PROMPT,
    "validate": VALIDATE_PROMPT,
    "reframe": REFRAME_PROMPT,
    "light_joke": LIGHT_JOKE_PROMPT
}

def generate_response(action, context):
    prompt = ACTION_PROMPTS[action]

    full_prompt = f"""
상황:
{context}

{prompt}

출력:
한 문장만 생성해라.
"""
    
    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "system", "content": "너는 사람과 자연스럽게 대화하는 친구다."},
            {"role": "user", "content": full_prompt}
        ],
        temperature=0.5
    )

    return response.choices[0].message.content.strip()