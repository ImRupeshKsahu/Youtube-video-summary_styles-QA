from typing import Iterable

from openai import OpenAI

from src.config import AppConfig


class DeepSeekClient:
    def __init__(self, config: AppConfig) -> None:
        self._client = OpenAI(
            api_key=config.deepseek_api_key,
            base_url=config.deepseek_base_url,
        )

    def complete(
        self,
        messages: Iterable[dict[str, str]],
        model: str,
        max_tokens: int = 1200,
        temperature: float = 0.2,
    ) -> str:
        request_args = {
            "model": model,
            "messages": list(messages),
            "max_tokens": max_tokens,
        }

        # DeepSeek's reasoning model does not support temperature controls.
        if model != "deepseek-reasoner":
            request_args["temperature"] = temperature

        response = self._client.chat.completions.create(**request_args)
        message = response.choices[0].message
        return (message.content or "").strip()
