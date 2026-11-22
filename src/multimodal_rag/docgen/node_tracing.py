"""Readable Langfuse traces for both docgen graphs (graph.py, hybrid_graph.py).

Langfuse's own LangGraph integration goes through LangChain's callback
system and needs the full `langchain` package, which this project doesn't
otherwise depend on -- so nodes are wrapped manually instead.

What a trace shows, and why:
- One "question <id>" span per question, holding every step taken for it,
  so a question's whole story can be opened as one block. It stays open
  across nodes (and across a pause for the human, within one process) and
  closes when the question ends: accepted, answered by the human, or left
  unanswered. Its output says which. A process restart loses the open
  span, not the run; later steps then attach to the trace itself.
- Each node's span says in words what it decided and why ("rejected: no
  limit was compared"), with WARNING on the steps a reader should notice --
  a rejection, an escalation, a question left unanswered -- instead of a
  dump of the state update.
- Model calls inside a node appear once, named by purpose (tracing's
  labelled_model_call); Pydantic AI agent runs and tool calls nest in too.

question_span_ids() hands the finished question spans to the evaluation
harness, which attaches the grader's verdict to each one afterwards.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, cast

from langgraph.errors import GraphBubbleUp

from ..tracing import (
    Level,
    child_span,
    end_span,
    get_langfuse_client,
    observation_ids,
    start_detached_span,
    traced_span,
    update_span,
)
from .nodes.retrieval import chunk_label

_STEP_NAMES = {
    "inspect_corpus": "outline the corpus",
    "select_next_question": "next question",
    "start_check": "start check",
    "clarify": "clarify",
    "attempt_answer": "search and draft",
    "validate_answer": "validate",
    "escalate": "out of retries",
    "ask_human": "ask the human",
    "harmonize_answers": "harmonize tone",
    "human_review": "human review",
    "generate_document": "export the document",
}

_open: dict[str, Any] = {}
"""f"{trace_id}:{question_id}" -> the open question span."""

_finished: dict[str, dict[str, str]] = {}
"""trace_id -> {question_id: observation_id} of closed question spans."""


def question_span_ids(trace_id: str) -> dict[str, str]:
    return dict(_finished.get(trace_id, {}))


@contextmanager
def question_block(question_id: str, question: str) -> Iterator[Any]:
    """The same per-question span for a design without a graph (Pydantic AI):
    open for the whole of one question's work, registered for scoring."""
    with traced_span(f"question {question_id}", input=question) as span:
        try:
            yield span
        finally:
            ids = observation_ids(span) if span is not None else None
            if ids:
                _finished.setdefault(ids[0], {})[question_id] = ids[1]


def _trace_id() -> str:
    client = get_langfuse_client()
    if client is None:
        return ""
    try:
        return client.get_current_trace_id() or ""
    except Exception:
        return ""


def _clip(text: Any, limit: int = 160) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _question_text(state: Any, question_id: str) -> str:
    for q in state.get("questions") or []:
        if q.get("id") == question_id:
            return str(q.get("text", ""))
    return ""


def _step_input(name: str, state: Any) -> dict[str, Any]:
    current = state.get("current") or {}
    if not current:
        return {}
    data: dict[str, Any] = {"question": _question_text(state, current["question_id"])}
    attempts = current.get("attempts") or []
    if name == "attempt_answer":
        data["attempt"] = len(attempts) + 1
        if attempts:
            data["previous rejection"] = attempts[-1].get("reason")
    if current.get("human_guidance"):
        data["the human's hint"] = current["human_guidance"]
    if name == "ask_human":
        data["asking"] = (current.get("escalation") or {}).get("question_for_human")
    return data


def _describe(name: str, state: Any, update: Any) -> tuple[Any, Level | None, str | None]:
    """(output, level, one-line status) for a finished node."""
    if not isinstance(update, dict):
        return update, None, None
    before = state.get("current") or {}
    after = update.get("current", before)
    qid = before.get("question_id")

    if name == "inspect_corpus":
        n = str(update.get("corpus_outline") or "").count("doc_id=")
        return None, None, f"listed {n} documents" if n else "outline already known"
    if name == "select_next_question":
        if not after:
            return None, None, "no question left"
        nqid = after["question_id"]
        return {"question": _question_text(state, nqid)}, None, f"next: {nqid}"
    if name == "clarify":
        if after and after.get("ask_first"):
            ask = (after.get("escalation") or {}).get("question_for_human", "")
            out = {"needs the person": True, "will ask": ask}
            return out, "WARNING", "needs the person first: " + _clip(ask, 100)
        return {"needs the person": False}, None, "can be answered from the documents"
    if name == "attempt_answer" and after:
        if after.get("valid") is False:
            reason = (after.get("attempts") or [{}])[-1].get("reason", "")
            return {"error": reason}, "ERROR", _clip(reason, 120)
        searches = [s for s in str(after.get("query") or "").split(" || ") if s]
        evidence = [chunk_label(c) for c in after.get("chunks") or []]
        out = {
            "searches and lookups": searches,
            "evidence used": evidence,
            "draft answer": after.get("answer"),
        }
        return out, None, f"{len(searches)} searches, {len(evidence)} passages, draft written"
    if name == "validate_answer":
        if not update:
            return None, None, "nothing to check: the attempt failed"
        if after is None:
            # answer_after_hint also finishes the question on a rejection, keeping
            # the draft with a warning: only the recorded answer tells the two apart.
            recorded = (update.get("answers") or {}).get(qid) or {}
            if recorded.get("accepted_by") == "unverified":
                attempts = recorded.get("attempts") or []
                reason = attempts[-1].get("reason", "") if attempts else ""
                out = {
                    "verdict": "rejected, answer kept with a warning",
                    "reason": reason,
                    "rejections so far": len(attempts),
                    "answer": recorded.get("text"),
                }
                status = f"rejected ({len(attempts)}): answer kept with a warning: "
                return out, "WARNING", status + _clip(reason, 90)
            return {"verdict": "accepted", "answer": before.get("answer")}, None, "accepted"
        if after.get("valid") is False:
            attempts = after.get("attempts") or []
            reason = attempts[-1].get("reason", "") if attempts else ""
            out = {"verdict": "rejected", "reason": reason, "rejections so far": len(attempts)}
            return out, "WARNING", f"rejected ({len(attempts)}): {_clip(reason, 110)}"
    if name == "escalate" and after:
        note = after.get("escalation") or {}
        return note, "WARNING", "asks the human: " + _clip(note.get("question_for_human"), 110)
    if name == "ask_human":
        if after is None:
            answers = update.get("answers") or {}
            if qid in answers:
                text = answers[qid].get("text")
                return {"the human answered": text}, None, "the human answered"
            return None, "WARNING", "no reply: the question is left unanswered"
        hint = after.get("human_guidance")
        return {"the human's hint": hint}, None, "hint received: " + _clip(hint, 110)
    if name == "harmonize_answers":
        return None, None, f"{len(update.get('answers') or {})} answers rewritten for tone"
    return None, None, None


def _question_outcome(
    state: Any, update: dict[str, Any], qid: str
) -> tuple[dict[str, Any], Level | None]:
    answers = update.get("answers") or state.get("answers") or {}
    if qid in answers:
        answer = answers[qid]
        by = answer.get("accepted_by", "validation")
        return {"outcome": f"answered ({by})", "answer": answer.get("text")}, None
    return {"outcome": "no answer"}, "WARNING"


def _close(key: str, output: dict[str, Any], level: Level | None) -> None:
    span = _open.pop(key, None)
    if span is None:
        return
    ids = observation_ids(span)
    if ids:
        _finished.setdefault(ids[0], {})[key.split(":", 1)[1]] = ids[1]
    end_span(span, output=output, level=level, status_message=output.get("outcome"))


def traced_node[F: Callable[..., Any]](name: str, fn: F) -> F:
    step = _STEP_NAMES.get(name, name)

    @functools.wraps(fn)
    def wrapper(state: Any) -> Any:
        current = state.get("current") if isinstance(state, dict) else None
        qid = current.get("question_id") if isinstance(current, dict) else None
        trace = _trace_id()
        key = f"{trace}:{qid}" if qid and trace else ""
        if key and key not in _open:
            _open[key] = start_detached_span(
                f"question {qid}", input=_question_text(state, str(qid))
            )
        parent = _open.get(key) if key else None
        step_input = _step_input(name, state) if isinstance(state, dict) else {}
        context = (
            child_span(parent, step, input=step_input)
            if parent is not None
            else traced_span(step, input=step_input or None)
        )
        with context as span:
            try:
                update = fn(state)
            except GraphBubbleUp:
                # interrupt(): the run pauses here and this node re-runs on resume.
                asked = ((current or {}).get("escalation") or {}).get("question_for_human")
                update_span(
                    span,
                    output={"asked": asked} if asked else None,
                    level="WARNING",
                    status_message="paused: waiting for the human",
                )
                raise
            except Exception as exc:
                update_span(span, level="ERROR", status_message=_clip(exc, 200))
                raise
            output, level, status = _describe(name, state, update)
            update_span(span, output=output, level=level, status_message=status)

        if isinstance(update, dict) and trace:
            if key and "current" in update and update["current"] is None:
                _close(key, *_question_outcome(state, update, cast(str, qid)))
            nxt = update.get("current")
            if name == "select_next_question" and isinstance(nxt, dict):
                for open_key in [k for k in _open if k.startswith(f"{trace}:")]:
                    if open_key != f"{trace}:{nxt['question_id']}":
                        _close(open_key, {"outcome": "left for later"}, "WARNING")
            if name == "harmonize_answers":
                for open_key in [k for k in _open if k.startswith(f"{trace}:")]:
                    _close(open_key, {"outcome": "no answer"}, "WARNING")
        return update

    return cast(F, wrapper)
