"""The Pydantic AI model wrapper used by docgen/agents/.

Pydantic AI talks to the backend through the OpenAI SDK directly -- it never
goes through litellm, so neither LiteLLMProvider's privacy guard call nor its
usage metering applies on its own. factory.get_pydantic_ai_model() runs the
privacy guard itself; MeteredModel restores the metering, so a Pydantic AI
request is counted exactly like a litellm one (see usage_meter.py).

Only providers/factory.py should construct this -- same rule as every other
concrete provider in this package.
"""

from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from .. import usage_meter
from .llm import REQUEST_TIMEOUT_SECONDS


class MeteredModel(WrapperModel):
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await super().request(messages, model_settings, model_request_parameters)
        usage_meter.record(
            response.usage.input_tokens,
            response.usage.output_tokens,
            _request_text(messages),
            response.model_name or self.model_name,
        )
        return response


def _request_text(messages: list[ModelMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        instructions = getattr(message, "instructions", None)
        if instructions:
            parts.append(str(instructions))
        for part in message.parts:
            content = getattr(part, "content", None)
            if isinstance(content, str):
                parts.append(content)
            elif content is not None:
                parts.append(str(content))
    return "\n".join(parts)


def build_openai_compatible_model(
    model_name: str, base_url: str | None, api_key: str | None, temperature: float | None = None
) -> Any:
    # litellm-style "openai/gpt-4o-mini" names mean nothing to the OpenAI
    # SDK -- strip the routing prefix so .env can stay shared between both.
    name = model_name.split("/", 1)[1] if model_name.startswith("openai/") else model_name
    # Bounded on purpose: the SDK default is a 600 s timeout with 2 retries,
    # so one response that never arrives could stall a run for 30 minutes
    # (seen during the agent comparison, alongside a Langfuse export timeout).
    client = AsyncOpenAI(
        base_url=base_url, api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=3
    )
    return MeteredModel(
        OpenAIChatModel(
            name,
            provider=OpenAIProvider(openai_client=client),
            settings=None if temperature is None else {"temperature": temperature},
        )
    )
