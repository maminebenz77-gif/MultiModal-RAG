"""Counts LLM requests and tokens inside an explicit measuring window.

Exists so the agent comparison (evaluation/agent_comparison/) can put the
SAME cost number on three very different code paths: the LangGraph variant
calls the model through litellm (providers/llm.py), the Pydantic AI
variants call it through the OpenAI SDK (providers/factory.py's
get_pydantic_ai_model). Both report into this one meter, at the point
where each response comes back, so neither variant's cost depends on how
its own framework happens to aggregate usage.

Outside a `measure()` window, record() is a no-op -- production code pays
nothing, and calls made while scoring (the LLM judge) are deliberately
excluded by simply running them outside the window.

A module-level accumulator rather than a contextvar: LangGraph runs nodes
on worker threads and Pydantic AI runs sync tools in a thread executor, and
a contextvar set on the caller's thread is not guaranteed to be visible in
either. The harness runs one variant at a time, so one global window is
both sufficient and correct.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    prompts: list[tuple[float, str]] = field(default_factory=list)
    """(time, request text) per request -- kept only for the window, so the
    comparison can prove a human's hint really reached a LATER model request
    instead of trusting that the code path passes it along."""
    by_model: dict[str, list[int]] = field(default_factory=dict)
    """model -> [input tokens, output tokens], so a run mixing two models is
    priced per model instead of at one model's rate."""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


_lock = threading.Lock()
_active: Usage | None = None


def record(
    input_tokens: int | None,
    output_tokens: int | None,
    prompt_text: str = "",
    model: str = "",
) -> None:
    with _lock:
        if _active is None:
            return
        _active.requests += 1
        _active.input_tokens += input_tokens or 0
        _active.output_tokens += output_tokens or 0
        _active.prompts.append((time.time(), prompt_text))
        if model:
            totals = _active.by_model.setdefault(model, [0, 0])
            totals[0] += input_tokens or 0
            totals[1] += output_tokens or 0


@contextmanager
def measure() -> Iterator[Usage]:
    global _active
    usage = Usage()
    with _lock:
        if _active is not None:
            raise RuntimeError("usage_meter.measure() windows cannot be nested")
        _active = usage
    try:
        yield usage
    finally:
        with _lock:
            _active = None
