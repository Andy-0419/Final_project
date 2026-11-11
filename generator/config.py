from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class GenerationConfig:
    # dialogue_policy/inference/chat_cli.py generate_response defaults.
    model: str = 'gpt-4.1'
    temperature: float | None = .5
    max_output_tokens: int = 512
    timeout: float = 60.
    llm_history_messages: int | None = None

    def __post_init__(self):
        if not self.model.strip(): raise ValueError('Model is required')
        if self.temperature is not None and (not math.isfinite(self.temperature) or not 0<=self.temperature<=2):
            raise ValueError('Temperature must be in [0,2] or None')
        if type(self.max_output_tokens) is not int or self.max_output_tokens<1 or not math.isfinite(self.timeout) or self.timeout<=0:
            raise ValueError('Output tokens and timeout must be positive')
        if self.llm_history_messages is not None and (type(self.llm_history_messages) is not int or self.llm_history_messages<1):
            raise ValueError('LLM history limit must be positive or None')

    def public_dict(self):
        return asdict(self)
