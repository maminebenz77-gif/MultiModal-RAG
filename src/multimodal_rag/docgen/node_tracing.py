"""A Langfuse span per graph node, for both docgen graphs.

Langfuse's own LangGraph integration goes through LangChain's callback
system and needs the full `langchain` package, which this project doesn't
otherwise depend on -- so nodes are wrapped manually instead, the same
choice tracing.py already made for litellm. The span is opened on the
thread the node runs on, so anything the node does (a retrieval, an LLM
call, a whole Pydantic AI agent run with its tool calls) nests inside it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, cast

from ..tracing import traced_span, update_span_output


def _brief(update: Any) -> Any:
    if not isinstance(update, dict):
        return update
    brief: dict[str, Any] = {}
    current = update.get("current")
    if isinstance(current, dict):
        brief["current"] = {
            k: current.get(k)
            for k in ("question_id", "query", "answer", "valid", "doc_ids", "escalation")
            if k in current
        }
        brief["current"]["attempts"] = len(current.get("attempts", []))
    for key in ("answers", "usage", "corpus_outline"):
        if key in update:
            brief[key] = update[key]
    return brief or sorted(update)


def traced_node[F: Callable[..., Any]](name: str, fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(state: Any) -> Any:
        current = state.get("current") if isinstance(state, dict) else None
        with traced_span(
            f"node:{name}",
            input={
                "question_id": current.get("question_id") if isinstance(current, dict) else None,
            },
        ) as span:
            update = fn(state)
            update_span_output(span, _brief(update))
            return update

    return cast(F, wrapper)
