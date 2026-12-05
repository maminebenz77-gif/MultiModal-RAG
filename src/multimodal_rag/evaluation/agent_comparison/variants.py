"""One uniform way to run each variant over one dossier's questions.

Every runner gets the same inputs (sources, questions, a fresh tool recorder,
a fresh simulated human) and returns the same RunRecord, measured the same
way: wall-clock time and usage_meter's window around the whole run, judge
calls excluded (scoring happens later, outside the window).
"""

from __future__ import annotations

import tempfile
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any, Literal

from langgraph.types import Command

from ... import usage_meter
from ...config import get_settings
from ...docgen.agents import DocgenAgents
from ...docgen.checkpointer import build_checkpointer
from ...docgen.enhancements import NONE, Enhancements
from ...docgen.graph import build_graph
from ...docgen.hybrid_graph import build_hybrid_graph
from ...docgen.node_tracing import question_span_ids
from ...docgen.openai_sdk import SdkAgents, run_openai_sdk_docgen
from ...docgen.pydantic_agent import build_orchestrator, run_pydantic_docgen
from ...docgen.sources import SourceSpec
from ...docgen.stack import DocgenStack
from ...docgen.state import DocGenState, Question
from ...docgen.tools import DocgenTools, ToolRecorder
from ...providers.factory import get_openai_agents_model
from ...tracing import observation_ids, trace_attributes, traced_span, update_span_output
from .human import SimulatedHuman

Variant = Literal["langgraph", "pydantic", "hybrid", "openai_sdk"]
VARIANTS: list[Variant] = ["langgraph", "pydantic", "hybrid"]
"""What run.py's full comparison runs. openai_sdk (D) came later and runs
only through tune.py, so a full run's cost didn't silently grow."""


@dataclass
class QuestionOutcome:
    question_id: str
    answer: str | None
    status: str
    reasoning_summary: str = ""
    note: str = ""
    """Why a question ended with no answer, when the variant can say."""


@dataclass
class RunRecord:
    variant: str
    field: str
    dossier: str
    repeat: int
    seconds: float = 0.0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    outcomes: list[QuestionOutcome] = dc_field(default_factory=list)
    tool_events: list[dict[str, Any]] = dc_field(default_factory=list)
    escalations: list[dict[str, Any]] = dc_field(default_factory=list)
    hint_reached_model: dict[str, bool] = dc_field(default_factory=dict)
    """question_id -> did the human's hint text appear in a model request made
    AFTER the reply? Proves the redirect is wired, per escalation."""
    tokens_by_model: dict[str, list[int]] = dc_field(default_factory=dict)
    """model -> [input, output] tokens; metrics.py prices each at its own rate."""
    trace_id: str | None = None
    question_spans: dict[str, str] = dc_field(default_factory=dict)
    """question_id -> Langfuse observation id of that question's span, so the
    grader's verdict can be attached to it after the run (tune.py)."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _initial_state(
    questions: list[Question], sources: list[SourceSpec], brief: str = ""
) -> DocGenState:
    return {
        "sources": sources,
        "questions": questions,
        "answers": {},
        "configuration": {"template": "", "format": "docx", "confirmed": True, "max_retries": 3},
        "review": {"decision": "pending", "flagged_question_ids": [], "guidance": None},
        "current": None,
        "usage": {"llm_calls": 0},
        "request": {"text": brief, "corrections": []},
        "output_path": None,
    }


def _drive_graph(graph: Any, state: DocGenState, human: SimulatedHuman) -> dict[str, Any]:
    """Runs a compiled docgen graph to the end, answering its interrupts the
    way a person at the UI would: ask_human -> the simulated human,
    human_review -> approve (first-pass quality, no human edits)."""
    config: Any = {
        "configurable": {"thread_id": f"cmp-{uuid.uuid4().hex[:8]}"},
        "recursion_limit": 300,
    }
    result: dict[str, Any] = graph.invoke(state, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if payload["kind"] == "ask_human":
            reply = human.ask(payload["question_id"], payload["question"], payload["message"])
            resume: dict[str, Any] = {"action": reply.action, "text": reply.text}
        elif payload["kind"] == "human_review":
            resume = {"action": "approve", "question_ids": [], "text": ""}
        else:
            raise AssertionError(f"Unexpected interrupt in an automated run: {payload['kind']}")
        result = graph.invoke(Command(resume=resume), config)
    return result


def _graph_outcomes(final: dict[str, Any]) -> list[QuestionOutcome]:
    return [
        QuestionOutcome(
            q["id"],
            final["answers"][q["id"]]["text"] if q["id"] in final["answers"] else None,
            q["status"],
        )
        for q in final["questions"]
    ]


def run_variant(
    variant: Variant,
    *,
    stack: DocgenStack,
    agents: DocgenAgents,
    sources: list[SourceSpec],
    questions: list[Question],
    hints: dict[str, str],
    field_name: str,
    dossier: str,
    repeat: int,
    brief: str = "",
    enhancements: Enhancements = NONE,
    run_label: str = "",
    step_llms: dict[str, Any] | None = None,
) -> RunRecord:
    """`run_label` names the evaluation run (e.g. "langgraph/A10"): it becomes
    the Langfuse session, so all dossier traces of one run sit together."""
    record = RunRecord(variant, field_name, dossier, repeat)
    settings = get_settings()
    recorder = ToolRecorder()
    tools = DocgenTools(stack.retriever, stack.keyword_store, recorder)
    human = SimulatedHuman(hints)
    started = time.time()
    with (
        usage_meter.measure() as usage,
        tempfile.TemporaryDirectory() as tmp,
        trace_attributes(
            session_id=run_label or None,
            tags=[t for t in (variant, settings.llm_model, run_label) if t],
            trace_name=f"{run_label or variant} · {field_name}/{dossier} r{repeat}",
        ),
        traced_span(
            f"{run_label or variant} · {field_name}/{dossier} r{repeat}",
            as_type="agent",
            input={"questions": [q["text"] for q in questions]},
            metadata={
                "variant": variant,
                "run": run_label,
                "dossier": f"{field_name}/{dossier}",
                "repeat": repeat,
                "model": settings.llm_model,
                "temperature": settings.llm_temperature,
                "switches": enhancements.on(),
                "strong model steps": sorted(step_llms or {}),
                "brief": brief,
            },
        ) as span,
    ):
        ids = observation_ids(span) if span is not None else None
        record.trace_id = ids[0] if ids else None
        try:
            if variant in ("pydantic", "openai_sdk"):
                if variant == "pydantic":
                    results = run_pydantic_docgen(
                        agents,
                        build_orchestrator(agents.model),
                        tools,
                        sources,
                        questions,
                        human,
                        brief=brief,
                        enhancements=enhancements,
                    )
                else:
                    results = run_openai_sdk_docgen(
                        SdkAgents(get_openai_agents_model(settings), settings.llm_temperature),
                        tools,
                        sources,
                        questions,
                        human,
                        brief=brief,
                        enhancements=enhancements,
                    )
                record.outcomes = [
                    QuestionOutcome(
                        q["id"],
                        results[q["id"]].text if q["id"] in results else None,
                        results[q["id"]].status if q["id"] in results else "missing",
                        results[q["id"]].reasoning_summary if q["id"] in results else "",
                        results[q["id"]].error if q["id"] in results else "never attempted",
                    )
                    for q in questions
                ]
            else:
                with build_checkpointer(Path(tmp) / "checkpoints.sqlite") as checkpointer:
                    if variant == "langgraph":
                        graph = build_graph(
                            stack,
                            checkpointer=checkpointer,
                            output_dir=Path(tmp),
                            tools=tools,
                            enhancements=enhancements,
                            step_llms=step_llms,
                        )
                    else:
                        graph = build_hybrid_graph(
                            agents,
                            tools,
                            checkpointer=checkpointer,
                            output_dir=Path(tmp),
                            enhancements=enhancements,
                        )
                    final = _drive_graph(graph, _initial_state(questions, sources, brief), human)
                record.outcomes = _graph_outcomes(final)
        except Exception:
            record.error = traceback.format_exc()[-2000:]
        update_span_output(span, {o.question_id: o.answer for o in record.outcomes})
    record.seconds = time.time() - started
    record.requests, record.input_tokens = usage.requests, usage.input_tokens
    record.output_tokens = usage.output_tokens
    record.tokens_by_model = {m: list(t) for m, t in usage.by_model.items()}
    record.tool_events = [asdict(e) for e in recorder.events]
    record.escalations = human.as_dicts()
    if record.trace_id:
        record.question_spans = question_span_ids(record.trace_id)
    for esc in record.escalations:
        if esc["action"] != "reformulate":
            continue
        probe = esc["reply_text"][:60]
        record.hint_reached_model[esc["question_id"]] = any(
            at >= esc["at"] and probe in text for at, text in usage.prompts
        )
    return record
