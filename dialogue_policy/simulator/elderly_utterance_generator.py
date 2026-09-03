from dialogue_policy.simulator.persona_prompt_builder import build_persona_prompt
from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_elderly_utterance(
    persona,
    current_state,
    conversation_history: list,
    last_agent_response: str 
) -> str:

    prompt = build_persona_prompt(persona, current_state)

    messages = []

    for turn in conversation_history:
        messages.append({
            "role": "user",
            "content": turn["agent"]
        })

        messages.append({
            "role": "assistant",
            "content": turn["elderly"]
        })

    messages.append({
        "role": "user",
        "content": last_agent_response
    })

    response = client.responses.create(
        model="gpt-4.1",
        instructions=prompt,
        input=messages
    )

    elderly_utterance = response.output_text.strip()

    return elderly_utterance
    

