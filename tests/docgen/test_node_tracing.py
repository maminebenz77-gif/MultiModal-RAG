"""What a docgen trace says, checked against a fake Langfuse client that
records every span instead of sending it anywhere."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest
from langgraph.errors import GraphInterrupt

from multimodal_rag import tracing
from multimodal_rag.docgen import node_tracing


class FakeSpan:
    def __init__(self, recorder: list[FakeSpan], name: str, **kwargs: Any) -> None:
        self.name, self.kwargs, self.updates, self.ended = name, kwargs, {}, False
        self.trace_id, self.id = "trace-1", f"obs-{len(recorder)}"
        recorder.append(self)
        self._recorder = recorder

    def update(self, **kwargs: Any) -> FakeSpan:
        self.updates.update(kwargs)
        return self

    def end(self) -> None:
        self.ended = True

    @contextmanager
    def _child(self, name: str, **kwargs: Any) -> Any:
        yield FakeSpan(self._recorder, name, parent=self.name, **kwargs)

    def start_as_current_observation(self, *, name: str, **kwargs: Any) -> Any:
        return self._child(name, **kwargs)


class FakeClient:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []

    def get_current_trace_id(self) -> str:
        return "trace-1"

    @contextmanager
    def _current(self, name: str, **kwargs: Any) -> Any:
        yield FakeSpan(self.spans, name, **kwargs)

    def start_as_current_observation(self, *, name: str, **kwargs: Any) -> Any:
        return self._current(name, **kwargs)

    def start_observation(self, *, name: str, **kwargs: Any) -> FakeSpan:
        return FakeSpan(self.spans, name, **kwargs)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    fake = FakeClient()
    monkeypatch.setattr(tracing, "get_langfuse_client", lambda: fake)
    monkeypatch.setattr(node_tracing, "get_langfuse_client", lambda: fake)
    monkeypatch.setattr(node_tracing, "_open", {})
    monkeypatch.setattr(node_tracing, "_finished", {})
    return fake


def _state(current: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "questions": [{"id": "q1", "text": "What is the density?", "status": "pending"}],
        "answers": {},
        "current": current,
    }


def _current(**extra: Any) -> dict[str, Any]:
    return {
        "question_id": "q1",
        "query": "density",
        "chunks": [],
        "answer": "812 kg/m3",
        "attempts": [],
        "valid": None,
        "human_guidance": None,
        **extra,
    }


def _span(client: FakeClient, name: str) -> FakeSpan:
    return next(s for s in client.spans if s.name == name)


def test_a_rejection_is_a_warning_that_says_why(client: FakeClient) -> None:
    rejected = {"query": "density", "chunks": [], "answer": "x", "reason": "No limit compared."}

    def validate(state: Any) -> dict[str, Any]:
        return {"current": {**state["current"], "valid": False, "attempts": [rejected]}}

    node_tracing.traced_node("validate_answer", validate)(_state(_current()))

    step = _span(client, "validate")
    assert step.kwargs["parent"] == "question q1"
    assert step.updates["level"] == "WARNING"
    assert step.updates["status_message"] == "rejected (1): No limit compared."


def test_an_accepted_answer_closes_the_question_block_and_registers_it(
    client: FakeClient,
) -> None:
    def validate(state: Any) -> dict[str, Any]:
        answers = {"q1": {"text": "812 kg/m3", "attempts": [], "accepted_by": "validation"}}
        return {"answers": answers, "questions": state["questions"], "current": None}

    node_tracing.traced_node("validate_answer", validate)(_state(_current()))

    question = _span(client, "question q1")
    assert question.ended
    assert question.updates["output"]["outcome"] == "answered (validation)"
    assert node_tracing.question_span_ids("trace-1") == {"q1": question.id}


def test_a_pause_for_the_human_is_labelled_a_pause_not_an_error(client: FakeClient) -> None:
    note = {"question_for_human": "Which engine variant?"}

    def ask_human(state: Any) -> dict[str, Any]:
        raise GraphInterrupt(())

    with pytest.raises(GraphInterrupt):
        node_tracing.traced_node("ask_human", ask_human)(_state(_current(escalation=note)))

    step = _span(client, "ask the human")
    assert step.updates["status_message"] == "paused: waiting for the human"
    assert step.updates["output"] == {"asked": "Which engine variant?"}
    assert not _span(client, "question q1").ended


def test_named_model_calls_replace_the_generic_generation_name(client: FakeClient) -> None:
    with (
        tracing.labelled_model_call("check answer"),
        tracing.traced_generation("generate", "gpt-test", []),
    ):
        pass
    assert client.spans[-1].name == "model · check answer"


def test_a_draft_kept_after_its_last_rejection_is_a_warning_not_accepted(
    client: FakeClient,
) -> None:
    """answer_after_hint finishes the question on a rejection; the step used
    to say "accepted" because the question was done."""
    attempts = [{"query": "q", "chunks": [], "answer": "x", "reason": "Earlier failure missed."}]

    def validate(state: Any) -> dict[str, Any]:
        kept = {
            "text": "It passed.\n\nNot fully confirmed",
            "attempts": attempts,
            "accepted_by": "unverified",
        }
        return {"answers": {"q1": kept}, "questions": state["questions"], "current": None}

    node_tracing.traced_node("validate_answer", validate)(_state(_current()))

    step = _span(client, "validate")
    assert step.updates["level"] == "WARNING"
    assert step.updates["status_message"] == (
        "rejected (1): answer kept with a warning: Earlier failure missed."
    )
    assert _span(client, "question q1").updates["output"]["outcome"] == "answered (unverified)"
