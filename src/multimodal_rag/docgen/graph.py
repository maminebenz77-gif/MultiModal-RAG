"""Builds and compiles the per-question subgraph: select a pending
question, attempt an answer (formulate a search query, retrieve, draft
an answer), validate it, and either accept it, loop back with the
rejection reason, or -- once retries run out -- escalate to a real
human via nodes/escalation.py's ask_human, pausing with
LangGraph's interrupt(). Once no questions are left pending,
harmonize_answers runs once over the full set, then goes straight to
END for now -- human_review (a later phase) replaces that edge once it
exists, the same placeholder pattern escalate()/ask_human followed
before Phase 7 landed.

A checkpointer is only required to RESUME an interrupt (via
Command(resume=...)), not to reach one -- so build_graph's
checkpointer parameter defaults to None, and only real runs (and tests
that actually resume) need to pass one.

attempt_answer and validate_answer are each wrapped in a try/except AND
given a LangGraph retry_policy: the retry_policy handles a genuinely
transient failure automatically (a dropped connection, a 5xx from the
LLM provider -- see langgraph.types.default_retry_on, which already
excludes ValueError/TypeError/OSError-family exceptions, including our
own ValidationParseError, from automatic retry, since those mean "the
model responded badly," not "the network blipped"); the try/except is
what stops a PERSISTENT failure -- one that survives those automatic
attempts too -- from crashing the whole run and losing every other
question's completed work. It's converted into a rejected attempt with
the technical reason recorded, so it flows through the exact same
retry/escalate logic a substantive rejection would.

human_review (after harmonize_answers) pauses for a final approve/edit
decision -- a third, different use of the same interrupt()/
response_schema mechanism ask_human and reformulate_for_confirmation
already use. Approving runs generate_document (nodes/export.py, the
last node, deterministic -- no LLM call) and then ends. Requesting
edits only flips the FLAGGED
questions' status back to "pending" -- they flow through the exact
same select_next_question -> attempt_answer -> validate_answer loop
everything else already went through (select_next_question seeds
their InProgress.human_guidance from the review's own feedback), and
once nothing is pending again, harmonize_answers and human_review
simply run again over the full, now-updated set -- nothing needed to
special-case "this is a second pass."

validate_node calls record_answer directly on a valid verdict rather
than routing to a separate "accept" node -- unlike ask_human (which
MUST stay separate from escalate(), since interrupt() raises instead
of returning), validate_node always returns normally, so there's no
structural reason to keep "judge" and "finalize" in two node hops.

route_at_start decides whether a run needs the configuration loop at
all: state["configuration"]["confirmed"] already being True (every
test from earlier phases sets this directly, with questions already
populated) skips interpret_request/reformulate_for_confirmation/
freeze_configuration entirely and goes straight to
select_next_question, unchanged -- a real run starts with confirmed
False and a request.text to interpret instead.

Both LLM-calling nodes track how many real calls they made in
state["usage"]["llm_calls"] (validate_answer's ValidationResult.llm_called
says whether its own zero-chunks short-circuit skipped the call) -- a
running total a caller (docgen/cli.py) can show live via graph.stream()
rather than only knowing it after the whole run finishes.

Nodes that need real dependencies (a Retriever, an LLMProvider) are
built as closures inside build_graph() -- the simplest way to hand
them in without threading LangGraph's own config/context mechanism
through, and it keeps nodes/answering.py's functions free of any
graph-building, error-handling, or usage-tracking concern.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy

from ..providers.base import LLMProvider
from ..providers.factory import get_llm
from ..tracing import labelled_model_call, traced_span, update_span
from .enhancements import NONE, Enhancements
from .guidance import keep_doubt_note, unverified
from .node_tracing import traced_node
from .nodes.answering import (
    escalate,
    formulate_search,
    generate_answer_text,
    out_of_retries_after_hint,
    prior_qa_pairs,
    question_by_id,
    record_answer,
    route_after_human,
    route_after_select,
    route_after_validation,
    select_next_question,
)
from .nodes.clarify import clarify_question, note_for
from .nodes.configuration import (
    InterpretParseError,
    build_questions,
    freeze_configuration,
    interpret_request_text,
    reformulate_for_confirmation,
    route_after_confirmation,
)
from .nodes.escalation import ask_human, write_escalation_note
from .nodes.export import DEFAULT_OUTPUT_DIR, generate_document
from .nodes.harmonize import HarmonizeParseError, harmonize_answers_text
from .nodes.retrieval import chunk_label
from .nodes.review import human_review, route_after_review
from .stack import DocgenStack
from .state import Attempt, DocGenState, InProgress
from .table_query import Filter
from .tools import DocgenTools, as_evidence
from .validation import validate_answer

_TRANSIENT_RETRY = RetryPolicy(max_attempts=3)

_NOT_FOUND = re.compile(
    r"\b(not (found|provided|included|specified|reported|mentioned|available|stated|given)"
    r"|does not (include|provide|contain|specify|mention|state|report)|do not (include|provide|"
    r"contain|specify|mention|state|report)|no (information|data|mention|record)|insufficient "
    r"information|cannot be (determined|confirmed|verified))\b",
    re.IGNORECASE,
)


DOUBT_REASON = (
    "The answer says the information is missing after a single search plan. Before concluding, "
    "search other documents in the outline (scans and images, spreadsheets, declarations, "
    "reference documents) with different terms."
)


EXPLORE_TEMPERATURE = 0.7


def _explore_llm() -> LLMProvider:
    from ..config import get_settings
    from ..providers.factory import llm_from_override

    s = get_settings()
    return llm_from_override(
        s.llm_provider,
        s.llm_model,
        s.llm_base_url,
        s.llm_api_key,
        allow_external=s.allow_external,
        temperature=EXPLORE_TEMPERATURE,
    )


def says_not_found(answer: str) -> bool:
    return bool(_NOT_FOUND.search(answer or ""))


def _route_at_start(state: DocGenState) -> Literal["answer", "configure"]:
    return "answer" if state["configuration"]["confirmed"] else "configure"


def build_graph(
    stack: DocgenStack,
    llm: LLMProvider | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tools: DocgenTools | None = None,
    enhancements: Enhancements = NONE,
    step_llms: dict[str, LLMProvider] | None = None,
) -> CompiledStateGraph:
    """`step_llms` gives chosen steps their own model -- keys "clarify", "plan",
    "plan_retry", "write", "check", "note", "harmonize"; any other step uses
    `llm`. This is how a stronger model is spent only where it pays off."""
    llm = llm or get_llm()
    e = enhancements
    step_llms = step_llms or {}

    def llm_for(step: str) -> LLMProvider:
        return step_llms.get(step, llm)

    if "plan_retry" in step_llms:
        explore_llm = step_llms["plan_retry"]
    else:
        explore_llm = _explore_llm() if e.explore_retries else llm_for("plan")

    def brief_of(state: DocGenState) -> str:
        # The user's own words about what they are working on -- the only
        # place a run's domain comes from (docgen/guidance.py).
        return (state.get("request") or {}).get("text", "") or ""

    def run_plan(plan: Any, question: Any, sources: list[Any], tool_notes: list[str]) -> list[Any]:
        assert tools is not None
        role_of, name_of = {}, {}
        for source in sources:
            for outline in tools.outline(source):
                role_of[outline.doc_id] = source.role
                name_of[outline.doc_id] = outline.filename
        chunks: list[Any] = []
        for query, doc_ids in plan.all_searches():
            searched_in = [name_of.get(d, d) for d in doc_ids or []] or "all documents"
            with traced_span(
                "search", as_type="retriever", input={"query": query, "in": searched_in}
            ) as span:
                found = tools.search_sources(query, sources, doc_ids, question["id"])
                update_span(
                    span,
                    output=[
                        f"{chunk_label(c)}: {' '.join(c.chunk.text.split())[:200]}" for c in found
                    ],
                    status_message=f"{len(found)} passages",
                )
            chunks.extend(found)
        if e.table_tool:
            for t in plan.tables[:2]:
                if t.doc_id in role_of:
                    with traced_span(
                        "table lookup",
                        as_type="tool",
                        input={
                            "in": name_of.get(t.doc_id, t.doc_id),
                            "filters": t.filters,
                            "sort by": t.sort_by,
                            "descending": t.descending,
                        },
                    ) as span:
                        text = tools.query_table(
                            t.doc_id,
                            [Filter(**f) for f in t.filters],
                            t.sort_by,
                            t.descending,
                            t.limit,
                            sources,
                            question["id"],
                        )
                        update_span(
                            span,
                            output=text,
                            status_message=text.splitlines()[0] if text else "no result",
                            level="WARNING" if text.startswith("0 of ") else None,
                        )
                    if not text.startswith("0 of "):
                        # A zero-match explanation helps the retry planner (below),
                        # not the draft: as evidence it is clutter the answer may
                        # be built on.
                        chunks.append(as_evidence(text, t.doc_id, "table query", role_of[t.doc_id]))
                    # The retry planner only sees an attempt's `query` text, so the
                    # table query and its outcome go there too -- otherwise a query
                    # that matched nothing is repeated blind on the next attempt.
                    filt = " and ".join(f"{f['column']} {f['op']} {f['value']}" for f in t.filters)
                    # Everything before the rows: the count plus any note (no such
                    # sort column, rows not read), which is what a retry should act on.
                    status = " ".join(text.split("\n\n", 1)[0].split())
                    tool_notes.append(f"table query [{filt}] -> {status}")
        if e.image_tool:
            for doc_id, image_question in plan.images[:2]:
                if doc_id in role_of:
                    asked = image_question or question["text"]
                    with (
                        traced_span(
                            "read image",
                            as_type="tool",
                            input={"in": name_of.get(doc_id, doc_id), "question": asked},
                        ) as span,
                        labelled_model_call("read image"),
                    ):
                        text = tools.inspect_image(doc_id, asked, sources, question["id"])
                        update_span(span, output=text)
                    chunks.append(as_evidence(text, doc_id, "image reading", role_of[doc_id]))
        return chunks

    def clarify_node(state: DocGenState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        if current.get("clarified") or current["human_guidance"] or current["attempts"]:
            return {"current": {**current, "clarified": True}}
        question = question_by_id(state["questions"], current["question_id"])
        decision, called = clarify_question(question["text"], brief_of(state), llm_for("clarify"))
        update: dict[str, Any] = {
            "current": {**current, "clarified": True},
            "usage": {"llm_calls": state["usage"]["llm_calls"] + (1 if called else 0)},
        }
        if decision.needs_requester_info:
            update["questions"] = escalate(state)["questions"]
            update["current"]["escalation"] = note_for(decision, question["text"])
            update["current"]["ask_first"] = True
        return update

    def route_after_clarify(state: DocGenState) -> Literal["ask", "attempt"]:
        current = state["current"]
        return "ask" if current is not None and current.get("ask_first") else "attempt"

    # The same inspect/search implementation the Pydantic AI agents wrap as
    # tools (docgen/tools.py) -- here called as fixed graph steps.
    tools = tools or DocgenTools(stack.retriever, stack.keyword_store)

    def inspect_corpus_node(state: DocGenState) -> dict[str, Any]:
        # Once per run, before the first question: the outline then rides
        # along in state for every formulate_search call.
        if state.get("corpus_outline"):
            return {}
        return {"corpus_outline": tools.inspect_corpus(state["sources"])}

    def escalate_node(state: DocGenState) -> dict[str, Any]:
        update = escalate(state)
        current = state["current"]
        assert current is not None
        question = question_by_id(state["questions"], current["question_id"])
        # Written HERE, not in ask_human: ask_human re-runs from its top on
        # every resume, and an LLM call there would repeat on each one.
        note, called = write_escalation_note(
            question["text"], current, llm_for("note"), focused=e.focused_escalation
        )
        return {
            **update,
            "current": {**current, "escalation": note},
            "usage": {"llm_calls": state["usage"]["llm_calls"] + (1 if called else 0)},
        }

    def interpret_request_node(state: DocGenState) -> dict[str, Any]:
        available_sources = sorted({source.role for source in state["sources"]})
        try:
            interpreted = interpret_request_text(
                state["request"]["text"], state["request"]["corrections"], available_sources, llm
            )
        except InterpretParseError:
            # The call succeeded; its output just didn't parse -- still
            # a real, billable call.
            return {"questions": [], "usage": {"llm_calls": state["usage"]["llm_calls"] + 1}}
        except Exception:
            # A provider/network failure -- no response ever came back.
            return {"questions": [], "usage": {"llm_calls": state["usage"]["llm_calls"]}}
        return {
            "questions": build_questions(interpreted),
            "configuration": {
                **state["configuration"],
                "format": interpreted.format,
                "template": interpreted.template,
            },
            "usage": {"llm_calls": state["usage"]["llm_calls"] + 1},
        }

    def harmonize_node(state: DocGenState) -> dict[str, Any]:
        try:
            harmonized = harmonize_answers_text(
                state["questions"], state["answers"], llm_for("harmonize")
            )
        except HarmonizeParseError:
            # The call succeeded; its output just didn't parse -- fail
            # soft and keep the original answers, but still a real,
            # billable call.
            return {"usage": {"llm_calls": state["usage"]["llm_calls"] + 1}}
        except Exception:
            # A provider/network failure -- no response ever came back.
            return {"usage": {"llm_calls": state["usage"]["llm_calls"]}}
        answers = dict(state["answers"])
        for question_id, text in harmonized.items():
            if question_id in answers:
                before = answers[question_id]["text"]
                answers[question_id] = {
                    **answers[question_id],
                    "text": keep_doubt_note(before, text),
                }
        return {"answers": answers, "usage": {"llm_calls": state["usage"]["llm_calls"] + 1}}

    def attempt_answer_node(state: DocGenState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        question = question_by_id(state["questions"], current["question_id"])
        calls = 0
        try:
            # A retry (rejected attempts exist) plans with the exploring model.
            planner = explore_llm if current["attempts"] else llm_for("plan")
            plan = formulate_search(
                question["text"],
                prior_qa_pairs(state),
                current["attempts"],
                current["human_guidance"],
                state.get("corpus_outline"),
                planner,
                brief=brief_of(state),
                enhancements=e,
            )
            calls += 1
            sources = [s for s in state["sources"] if s.role in question["sources_required"]]
            tool_notes: list[str] = []
            chunks = run_plan(plan, question, sources, tool_notes)
            query = " || ".join([q for q, _ in plan.all_searches()] + tool_notes)
            answer = generate_answer_text(
                question["text"],
                chunks,
                current["attempts"],
                current["human_guidance"],
                llm_for("write"),
                brief=brief_of(state),
                rules=e.answer_rules,
                guided=e.guided_search,
            )
            calls += 1
        except Exception as exc:
            attempt: Attempt = {
                "query": current["query"],
                "chunks": current["chunks"],
                "answer": "",
                "reason": f"Technical failure while attempting an answer: {exc}",
            }
            return {
                "current": {
                    **current,
                    "valid": False,
                    "attempts": [*current["attempts"], attempt],
                },
                "usage": {"llm_calls": state["usage"]["llm_calls"] + calls},
            }
        return {
            "current": {
                **current,
                "query": query,
                "chunks": chunks,
                "answer": answer,
                "doc_ids": plan.doc_ids,
                "valid": None,  # a fresh attempt, not yet judged -- clears any stale
                # False left over from the cycle that just got retried.
            },
            "usage": {"llm_calls": state["usage"]["llm_calls"] + calls},
        }

    def validate_node(state: DocGenState) -> dict[str, Any]:
        current = state["current"]
        assert current is not None
        if current["valid"] is False:
            # attempt_answer_node already failed and recorded its own
            # rejected attempt above -- there is no answer to judge.
            return {}
        question = question_by_id(state["questions"], current["question_id"])
        if e.doubt_not_found and not current["attempts"] and says_not_found(current["answer"]):
            # One search plan is a thin basis for "it isn't there": send the
            # first such answer back for a differently planned search, at no
            # model cost. A genuinely absent fact survives the second look.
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
            result = validate_answer(
                question["text"],
                current["answer"],
                current["chunks"],
                llm_for("check"),
                brief=brief_of(state),
                strict=e.strict_validator,
                hint=current["human_guidance"] if e.hint_to_validator else None,
            )
        except Exception as exc:
            # Reaching the except block means validate_answer did NOT
            # take its own zero-chunks short-circuit (that path never
            # raises) -- a real call was attempted before this failure.
            attempt: Attempt = {
                "query": current["query"],
                "chunks": current["chunks"],
                "answer": current["answer"],
                "reason": f"Technical failure while validating the answer: {exc}",
            }
            return {
                "current": {
                    **current,
                    "valid": False,
                    "attempts": [*current["attempts"], attempt],
                },
                "usage": {"llm_calls": state["usage"]["llm_calls"] + 1},
            }
        usage = {"llm_calls": state["usage"]["llm_calls"] + (1 if result.llm_called else 0)}
        if result.valid:
            return {
                **record_answer(state, current, current["answer"], "validation"),
                "usage": usage,
            }
        attempt = {
            "query": current["query"],
            "chunks": current["chunks"],
            "answer": current["answer"],
            "reason": result.reason,
        }
        attempts = [*current["attempts"], attempt]
        if e.answer_after_hint and out_of_retries_after_hint(state, current, attempts):
            done: InProgress = {**current, "attempts": attempts}
            text = unverified(current["answer"], result.reason)
            return {**record_answer(state, done, text, "unverified"), "usage": usage}
        return {
            "usage": usage,
            "current": {**current, "valid": False, "attempts": attempts},
        }

    def generate_document_node(state: DocGenState) -> dict[str, Any]:
        path = generate_document(
            state["questions"], state["answers"], state["configuration"], output_dir
        )
        return {"output_path": str(path)}

    builder = StateGraph(DocGenState)
    builder.add_node(
        "interpret_request",
        traced_node("interpret_request", interpret_request_node),
        retry_policy=_TRANSIENT_RETRY,
    )
    builder.add_node(
        "reformulate_for_confirmation",
        traced_node("reformulate_for_confirmation", reformulate_for_confirmation),
    )
    builder.add_node(
        "freeze_configuration", traced_node("freeze_configuration", freeze_configuration)
    )
    builder.add_node("inspect_corpus", traced_node("inspect_corpus", inspect_corpus_node))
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

    builder.add_conditional_edges(
        START,
        _route_at_start,
        {"configure": "interpret_request", "answer": "inspect_corpus"},
    )
    builder.add_edge("interpret_request", "reformulate_for_confirmation")
    builder.add_conditional_edges(
        "reformulate_for_confirmation",
        route_after_confirmation,
        {"frozen": "freeze_configuration", "revise": "interpret_request"},
    )
    builder.add_edge("freeze_configuration", "inspect_corpus")
    builder.add_edge("inspect_corpus", "select_next_question")
    builder.add_conditional_edges(
        "select_next_question",
        route_after_select,
        {"attempt": "clarify" if e.clarify_first else "attempt_answer", "end": "harmonize_answers"},
    )
    builder.add_edge("harmonize_answers", "human_review")
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {"approved": "generate_document", "edit_requested": "select_next_question"},
    )
    builder.add_edge("generate_document", END)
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
        {
            "select_next": "select_next_question",
            "retry": "attempt_answer",
            "escalate": "escalate",
        },
    )
    builder.add_edge("escalate", "ask_human")
    builder.add_conditional_edges(
        "ask_human",
        route_after_human,
        {"retry": "attempt_answer", "select_next": "select_next_question"},
    )

    return builder.compile(checkpointer=checkpointer)
