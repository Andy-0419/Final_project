"""Existing Chat Completions pattern, with injectable client for offline tests."""
import os
from .config import GenerationConfig


class GenerationError(RuntimeError):
    pass


class OpenAIGenerator:
    def __init__(self, config=None, client=None):
        self.config=config or GenerationConfig()
        self.client=client

    def generate_response(self, messages):
        if self.client is None:
            if not os.environ.get('OPENAI_API_KEY'):
                raise GenerationError('OPENAI_API_KEY is missing. Set the environment variable and retry the same turn.')
            from openai import OpenAI
            self.client=OpenAI(api_key=os.environ['OPENAI_API_KEY'],timeout=self.config.timeout,max_retries=0)
        kwargs=dict(model=self.config.model,messages=messages,max_completion_tokens=self.config.max_output_tokens,
                    timeout=self.config.timeout,store=False)
        if self.config.temperature is not None:
            kwargs['temperature']=self.config.temperature
        try:
            response=self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Do not persist raw provider text/request/headers that may contain credentials.
            raise GenerationError(f'OpenAI request failed ({type(exc).__name__}); check credentials, model parameters, network or timeout and retry.') from None
        if not response.choices or response.choices[0].finish_reason!='stop':
            raise GenerationError('OpenAI response was incomplete, refused or empty; no assistant message was committed.')
        text=response.choices[0].message.content
        if not isinstance(text,str) or not text.strip():
            raise GenerationError('OpenAI returned no assistant text; no assistant message was committed.')
        return text
