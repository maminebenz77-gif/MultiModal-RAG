"""The OpenAI Agents SDK model wrapper used by docgen/openai_sdk.py.

Like Pydantic AI (pydantic_ai_model.py), the SDK talks to the backend through
the OpenAI client directly, never through litellm -- so the privacy guard
(factory.get_openai_agents_model), the cost meter and the Langfuse
generation are added here.

Chat Completions, not the SDK's default Responses API: it is what the
Pydantic AI design uses and what any OpenAI-compatible backend offers.

Only providers/factory.py should construct this -- same rule as every other
concrete provider in this package.
"""

from __future__ import annotations

import json
from typing import Any

from agents import OpenAIChatCompletionsModel
from agents.items import ModelResponse
from openai import AsyncOpenAI

from .. import usage_meter
from ..tracing import traced_generation, update_span
from .llm import REQUEST_TIMEOUT_SECONDS


class MeteredChatModel(OpenAIChatCompletionsModel):
    async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
        system = args[0] if args else kwargs.get("system_instructions")
        items = args[1] if len(args) > 1 else kwargs.get("input")
        text = f"{system or ''}\n{json.dumps(items, default=str, ensure_ascii=False)}"
        name = str(self.model)
        with traced_generation("openai_sdk", name, [{"role": "user", "content": text}]) as span:
            response = await super().get_response(*args, **kwargs)
            usage_meter.record(
                response.usage.input_tokens, response.usage.output_tokens, text, name
            )
            if span is not None:
                update_span(
                    span,
                    output=[item.model_dump(exclude_none=True) for item in response.output],
                    usage_details={
                        "input": response.usage.input_tokens,
                        "output": response.usage.output_tokens,
                    },
                )
        return response


def build_chat_model(
    model_name: str, base_url: str | None, api_key: str | None, client: AsyncOpenAI | None = None
) -> MeteredChatModel:
    # litellm-style "openai/gpt-4.1" names mean nothing to the OpenAI client.
    name = model_name.split("/", 1)[1] if model_name.startswith("openai/") else model_name
    return MeteredChatModel(
        model=name,
        openai_client=client
        or AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=3
        ),
    )
