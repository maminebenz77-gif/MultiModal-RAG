"""Variant C: docgen/graph.py's exact topology, every LLM node a Pydantic AI
agent.

    START ─► select_next_question ──(none left)──► harmonize [Harmonizer]
               ▲     │                                  ─► human_review ─► generate_document ─► END
               │     ▼
               │  attempt_answer  [Answerer: inspect_corpus + search tools -> DraftAnswer]
               │     ▼
               │  validate_answer [Validator -> Verdict]
               │     ├─ valid ─────────────────────────► select_next_question
               │     ├─ invalid, retries left ─────────► attempt_answer
               │     └─ invalid, out of retries ─► escalate [Escalation writer]
               │                                     ─► ask_human (interrupt)
               └──── answer/skip          reformulate ─► attempt_answer

What stays LangGraph: the routing, the retry budget, interrupt() and the
checkpointer -- the parts that make a run pausable and resumable.
What becomes Pydantic AI: each step's reasoning -- the Answerer decides its
own searches (and whether to inspect the corpus) inside one node, and every
output is a validated type rather than parsed text.

The routers, select_next_question, ask_human, human_review and
generate_document are imported from the LangGraph variant unchanged, so a
behaviour difference between A and C can only come from the agent nodes.

Scope: the answering workflow. A run must start confirmed (questions
already set) -- turning free text into a question list stays the LangGraph
variant's configuration nodes, which the comparison doesn't exercise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from .agents import DocgenAgents
from .agents.deps import AnswerDeps
from .agents.validator import judge_sync
from .agents.writers import escalation_prompt, harmonize_prompt, note_from
from .enhancements import NONE, Enhancements
from .graph import DOUBT_REASON, EXPLORE_TEMPERATURE, says_not_found
from .guidance import brief_section, keep_doubt_note, unverified
from .node_tracing import traced_node
from .nodes.answering import (
    escalate,
    out_of_retries_after_hint,
    prior_qa_pairs,
    question_by_id,
    record_answer,
    route_after_human,
    route_after_select,
    route_after_validation,
    select_next_question,
)
from .nodes.clarify import ClarifyDecision, note_for
from .nodes.escalation import ask_human, fallback_note
from .nodes.export import DEFAULT_OUTPUT_DIR, generate_document
from .nodes.review import human_review, route_after_review
from .state import Attempt, DocGenState, InProgress
from .tools import DocgenTools

_TRANSIENT_RETRY = RetryPolicy(max_attempts=3)


def _calls(state: DocGenState, n: int) -> dict[str, int]:
    return {"llm_calls": state["usage"]["llm_calls"] + n}


def build_hybrid_graph(
    agents: DocgenAgents,
    tools: DocgenTools,
    checkpointer: BaseCheckpointSaver | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    enhancements: Enhancements = NONE,
) -> CompiledStateGraph:
    e = enhancements

    def brief_of(state: DocGenState) -> str:
        return (state.get("request") or {}).get("text", "") or ""

    def clarify_node(state: DocGenState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        if current.get("clarified") or current["human_guidance"] or current["attempts"]:
            return {"current": {**current, "clarified": True}}
        question = question_by_id(state["questions"], current["question_id"])
        update: dict[str, Any] = {"current": {**current, "clarified": True}}
        try:
            out = agents.clarifier.run_sync(
                f"{brief_section(brief_of(state))}\n## QUESTION\n{question['text']}"
            ).output
        except Exception:
            return update
        update["usage"] = _calls(state, 1)
        if out.needs_requester_info:
            decision = ClarifyDecision(True, out.missing_fact, out.question_for_human)
            update["questions"] = escalate(state)["questions"]
            update["current"]["escalation"] = note_for(decision, question["text"])
            update["current"]["ask_first"] = True
        return update

    def route_after_clarify(state: DocGenState) -> Literal["ask", "attempt"]:
        current = state["current"]
        return "ask" if current is not None and current.get("ask_first") else "attempt"

    def attempt_answer_node(state: DocGenState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        question = question_by_id(state["questions"], current["question_id"])
        related = "\n".join(f"- Q: {q}\n  A: {a}" for q, a in prior_qa_pairs(state))
        deps = AnswerDeps(
            tools=tools,
            sources=[s for s in state["sources"] if s.role in question["sources_required"]],
            question_id=question["id"],
            question=question["text"],
            related_context=related,
            human_guidance=current["human_guidance"],
            attempts=current["attempts"],
            brief=brief_of(state),
            enhancements=e,
        )
        try:
            # Same rule as the LangGraph design: a retry re-plans with some
            # randomness, so a deterministic first attempt isn't repeated verbatim.
            retry_settings: Any = (
                {"temperature": EXPLORE_TEMPERATURE}
                if e.explore_retries and current["attempts"]
                else None
            )
            result = agents.answerer.run_sync(
                "Answer the question.", deps=deps, model_settings=retry_settings
            )
        except Exception as exc:
            attempt: Attempt = {
                "query": "; ".join(deps.queries),
                "chunks": deps.evidence,
                "answer": "",
                "reason": f"Technical failure: {exc}"[:400],
            }
            return {
                "current": {**current, "valid": False, "attempts": [*current["attempts"], attempt]}
            }
        return {
            "current": {
                **current,
                "query": "; ".join(deps.queries),
                "chunks": deps.evidence,
                "answer": result.output.answer,
                "valid": None,
                "not_found": result.output.status == "not_in_documents"
                or says_not_found(result.output.answer),
            },
            "usage": _calls(state, result.usage.requests),
        }

    def validate_node(state: DocGenState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        if current["valid"] is False:
            return {}
        question = question_by_id(state["questions"], current["question_id"])
        if e.doubt_not_found and not current["attempts"] and current.get("not_found"):
            doubt: Attempt = {
                "query": current["query"],
                "chunks": current["chunks"],
                "answer": current["answer"],
                "reason": DOUBT_REASON,
            }
            return {
                "current": {**current, "valid": False, "attempts": [*current["attempts"], doubt]}
            }
        try:
            verdict = judge_sync(
                agents.validator,
                question["text"],
                current["answer"],
                current["chunks"],
                brief=brief_of(state),
                strict=e.strict_validator,
                hint=current["human_guidance"] if e.hint_to_validator else None,
            )
            valid, reason = verdict.valid, verdict.reason
        except Exception as exc:
            valid, reason = False, f"Technical failure while validating: {exc}"[:400]
        if valid:
            return {
                **record_answer(state, current, current["answer"], "validation"),
                "usage": _calls(state, 1 if current["chunks"] else 0),
            }
        attempt: Attempt = {
            "query": current["query"],
            "chunks": current["chunks"],
            "answer": current["answer"],
            "reason": reason,
        }
        attempts = [*current["attempts"], attempt]
        usage = _calls(state, 1 if current["chunks"] else 0)
        if e.answer_after_hint and out_of_retries_after_hint(state, current, attempts):
            done: InProgress = {**current, "attempts": attempts}
            text = unverified(current["answer"], reason)
            return {**record_answer(state, done, text, "unverified"), "usage": usage}
        return {
            "current": {**current, "valid": False, "attempts": attempts},
            "usage": usage,
        }

    def escalate_node(state: DocGenState) -> dict[str, Any]:
        update = escalate(state)
        current = state["current"]
        assert current is not None
        question = question_by_id(state["questions"], current["question_id"])
        try:
            out = agents.escalation_writer.run_sync(
                escalation_prompt(question["text"], current["attempts"], e.focused_escalation)
            ).output
            note, calls = note_from(out), 1
        except Exception:
            note, calls = fallback_note(question["text"], current), 0
        return {**update, "current": {**current, "escalation": note}, "usage": _calls(state, calls)}

    def harmonize_node(state: DocGenState) -> dict[str, Any]:
        if not state["answers"]:
            return {}
        try:
            out = agents.harmonizer.run_sync(
                harmonize_prompt(state["questions"], state["answers"])
            ).output
        except Exception:
            return {}
        answers = dict(state["answers"])
        for item in out.answers:
            if item.question_id in answers:
                before = answers[item.question_id]["text"]
                answers[item.question_id] = {
                    **answers[item.question_id],
                    "text": keep_doubt_note(before, item.text),
                }
        return {"answers": answers, "usage": _calls(state, 1)}

    def generate_document_node(state: DocGenState) -> dict[str, Any]:
        path = generate_document(
            state["questions"], state["answers"], state["configuration"], output_dir
        )
        return {"output_path": str(path)}

    def start_check(state: DocGenState) -> dict[str, Any]:
        if not state["configuration"]["confirmed"]:
            raise ValueError(
                "The hybrid graph needs a confirmed question list (see module docstring)."
            )
        return {}

    builder = StateGraph(DocGenState)
    builder.add_node("start_check", traced_node("start_check", start_check))
    builder.add_node(
        "select_next_question", traced_node("select_next_question", select_next_question)
    )
    builder.add_node(
        "attempt_answer",
        traced_node("attempt_answer", attempt_answer_node),
        retry_policy=_TRANSIENT_RETRY,
    )
    builder.add_node(
        "validate_answer",
        traced_node("validate_answer", validate_node),
        retry_policy=_TRANSIENT_RETRY,
    )
    builder.add_node(
        "escalate", traced_node("escalate", escalate_node), retry_policy=_TRANSIENT_RETRY
    )
    builder.add_node("ask_human", traced_node("ask_human", ask_human))
    builder.add_node(
        "harmonize_answers",
        traced_node("harmonize_answers", harmonize_node),
        retry_policy=_TRANSIENT_RETRY,
    )
    builder.add_node("human_review", traced_node("human_review", human_review))
    builder.add_node("generate_document", traced_node("generate_document", generate_document_node))

    builder.add_edge(START, "start_check")
    builder.add_edge("start_check", "select_next_question")
    builder.add_conditional_edges(
        "select_next_question",
        route_after_select,
        {"attempt": "clarify" if e.clarify_first else "attempt_answer", "end": "harmonize_answers"},
    )
    if e.clarify_first:
        builder.add_node(
            "clarify", traced_node("clarify", clarify_node), retry_policy=_TRANSIENT_RETRY
        )
        builder.add_conditional_edges(
            "clarify", route_after_clarify, {"ask": "ask_human", "attempt": "attempt_answer"}
        )
    builder.add_edge("attempt_answer", "validate_answer")
    builder.add_conditional_edges(
        "validate_answer",
        route_after_validation,
        {"select_next": "select_next_question", "retry": "attempt_answer", "escalate": "escalate"},
    )
    builder.add_edge("escalate", "ask_human")
    builder.add_conditional_edges(
        "ask_human",
        route_after_human,
        {"retry": "attempt_answer", "select_next": "select_next_question"},
    )
    builder.add_edge("harmonize_answers", "human_review")
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {"approved": "generate_document", "edit_requested": "select_next_question"},
    )
    builder.add_edge("generate_document", END)
    return builder.compile(checkpointer=checkpointer)
