"""Variant D: docgen's answering workflow on the OpenAI Agents SDK.

    for each question (a plain Python loop):
      Answerer agent -- a FRESH run, its own context
        tools: inspect_corpus, search, inspect_image, query_table, ask_human
      Checker agent -> accepted, or the reason goes back to the Answerer
    then: Harmonizer agent (the same tone pass the other designs run)

Tool bodies, instructions, the checker's rules and the retry/ask/keep rule
are the Pydantic AI design's own (agents/actions.py), so B against D
compares the two frameworks. Two differences are real:
- No orchestrator agent. B's only passed the questions on one by one; a loop
  does that without paying a model to do it.
- The SDK has no "reject this answer and retry" on the final output (its
  output guardrail only stops the run), so the retry is our own loop that
  appends the rejection to the conversation and runs again.

Like B, no checkpointing: ask_human blocks on a callable.

SDK ideas used here: Agent (instructions as a function, rebuilt each turn),
@function_tool (signature + docstring become the schema), is_enabled (offer
a tool or not), output_type (typed final answer), RunContextWrapper (how a
tool reaches our objects), max_turns (the cap on model calls).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Literal

from agents import (
    Agent,
    FunctionTool,
    ModelSettings,
    RunConfig,
    RunContextWrapper,
    Runner,
    function_tool,
)
from agents.exceptions import AgentsException
from agents.models.interface import Model
from openai import OpenAIError

from ..tracing import labelled_model_call, traced_span, update_span
from .agents import actions
from .agents.actions import OUTPUT_RETRIES
from .agents.deps import AnswerDeps, HumanChannel
from .agents.models import DraftAnswer, Harmonized, TableFilter, Verdict
from .agents.validator import _INSTRUCTIONS as CHECKER_INSTRUCTIONS
from .agents.validator import validator_prompt
from .agents.writers import _HARMONIZE_INSTRUCTIONS as HARMONIZE_INSTRUCTIONS
from .agents.writers import harmonize_prompt
from .enhancements import NONE, Enhancements
from .guidance import keep_doubt_note
from .node_tracing import question_block
from .pydantic_agent import QuestionResult
from .sources import SourceSpec
from .state import Answer, Question
from .tools import DocgenTools

MAX_TURNS = 50
"""Model calls one question's Answerer may make, retries included -- the same
cap Pydantic AI applies to B by default. The SDK's own default (10) would cut
questions off that B is allowed to finish."""

MAX_CHECKER_TURNS = 3

# The SDK uploads traces to OpenAI's dashboard by default; ours go to
# Langfuse only, like every other design.
_RUN_CONFIG = RunConfig(tracing_disabled=True)

Ctx = RunContextWrapper[AnswerDeps]


def _traced(name: str, args: dict[str, Any], call: Callable[[], str]) -> str:
    with traced_span(name, as_type="tool", input=args) as span:
        text = call()
        update_span(span, output=text, status_message=text.splitlines()[0] if text else "empty")
    return text


@function_tool
def inspect_corpus(ctx: Ctx) -> str:
    """List the documents in your sources: doc_id, file name, type, size, section
    headings, table columns and images. Content is not included -- use search."""
    return _traced("inspect_corpus", {}, lambda: actions.inspect_corpus(ctx.context))


@function_tool
def search(
    ctx: Ctx,
    query: str,
    source: Literal["task_docs", "reference_kb"],
    doc_ids: list[str] | None = None,
) -> str:
    """Search one source for passages relevant to `query`.

    Args:
        query: Specific search terms (property names, codes, values, units).
        source: 'task_docs' (the batch/lot dossier) or 'reference_kb' (specifications).
        doc_ids: Optional doc_ids from inspect_corpus to search only those documents.
    """
    args = {"query": query, "source": source, "doc_ids": doc_ids}
    return _traced("search", args, lambda: actions.search(ctx.context, query, source, doc_ids))


@function_tool(is_enabled=lambda ctx, agent: ctx.context.enhancements.image_tool)
def inspect_image(ctx: Ctx, doc_id: str, question: str) -> str:
    """Ask a specific question about the images (scans, photographed tables, charts) in one
    document, read again by a vision model. Use it when a value may be printed in an image.

    Args:
        doc_id: The document holding the image (from inspect_corpus or a search result).
        question: Exactly what to read from the image.
    """
    args = {"doc_id": doc_id, "question": question}
    return _traced(
        "inspect_image", args, lambda: actions.inspect_image(ctx.context, doc_id, question)
    )


@function_tool(is_enabled=lambda ctx, agent: ctx.context.enhancements.table_tool)
def query_table(
    ctx: Ctx,
    doc_id: str,
    filters: list[TableFilter],
    sort_by: str | None = None,
    descending: bool = False,
    limit: int = 10,
) -> str:
    """Exact row lookup in a spreadsheet: keep the rows matching every filter, optionally
    sorted by a column, and return the first `limit`. Use it for "which rows", "the highest /
    lowest / latest", or one entity's rows, instead of hoping a search returns the right rows.

    Args:
        doc_id: The spreadsheet's doc_id.
        filters: Column conditions that must all hold.
        sort_by: Optional column to sort by (numbers sort numerically).
        descending: Sort from highest to lowest.
        limit: How many rows to return (at most 50).
    """
    args = {
        "doc_id": doc_id,
        "filters": [f.model_dump() for f in filters],
        "sort_by": sort_by,
        "descending": descending,
        "limit": limit,
    }
    return _traced(
        "query_table",
        args,
        lambda: actions.query_table(ctx.context, doc_id, filters, sort_by, descending, limit),
    )


@function_tool(is_enabled=lambda ctx, agent: ctx.context.human is not None)
def ask_human(
    ctx: Ctx,
    what_i_searched: str,
    what_i_found: str,
    why_not_enough: str,
    question_for_human: str,
) -> str:
    """Ask the human requester for help when the documents cannot settle the question on
    their own (missing information, an ambiguity only they can resolve, a fact only they
    know). Explain clearly what you searched, what you found and why it is not enough.

    Args:
        what_i_searched: Which searches/documents you tried.
        what_i_found: The most relevant things you found, with values and document names.
        why_not_enough: Why that does not answer the question.
        question_for_human: ONE specific question for the human.
    """
    call = functools.partial(
        actions.ask_human,
        ctx.context,
        what_i_searched,
        what_i_found,
        why_not_enough,
        question_for_human,
    )
    return _traced("ask the human", {"question": question_for_human}, call)


TOOLS: list[FunctionTool] = [inspect_corpus, search, inspect_image, query_table, ask_human]


class SdkAgents:
    def __init__(self, model: Model, temperature: float | None = None) -> None:
        settings = ModelSettings(temperature=temperature)
        self.answerer: Agent[AnswerDeps] = Agent(
            name="answerer",
            model=model,
            model_settings=settings,
            instructions=lambda ctx, agent: (
                f"{actions.INSTRUCTIONS}\n\n{actions.question_context(ctx.context)}"
            ),
            tools=list(TOOLS),
            output_type=DraftAnswer,
        )
        self.checker: Agent[None] = Agent(
            name="checker",
            model=model,
            model_settings=settings,
            instructions=CHECKER_INSTRUCTIONS,
            output_type=Verdict,
        )
        self.harmonizer: Agent[None] = Agent(
            name="harmonizer",
            model=model,
            model_settings=settings,
            instructions=HARMONIZE_INSTRUCTIONS,
            output_type=Harmonized,
        )


def _check(agents: SdkAgents, d: AnswerDeps, output: DraftAnswer) -> Verdict:
    if not d.evidence:
        return Verdict(valid=False, reason="No passages were retrieved to support this answer.")
    prompt = validator_prompt(
        d.question,
        output.answer,
        d.evidence,
        d.brief,
        d.enhancements.strict_validator,
        d.human_guidance if d.enhancements.hint_to_validator else None,
    )
    with labelled_model_call("check answer"):
        result = Runner.run_sync(
            agents.checker, prompt, max_turns=MAX_CHECKER_TURNS, run_config=_RUN_CONFIG
        )
    verdict: Verdict = result.final_output
    return verdict


def answer_one(agents: SdkAgents, d: AnswerDeps) -> DraftAnswer | None:
    """Run the Answerer until the checker accepts (or the shared rule keeps
    the draft with a warning). None when it runs out of rejections."""
    history: Any = "Answer the question."
    turns_left = MAX_TURNS
    while True:
        with labelled_model_call("answerer"):
            result = Runner.run_sync(
                agents.answerer, history, context=d, max_turns=turns_left, run_config=_RUN_CONFIG
            )
        turns_left -= len(result.raw_responses)
        output: DraftAnswer = result.final_output
        with traced_span("check", input={"answer": output.answer}) as span:
            verdict = _check(agents, d, output)
            decision = actions.review(d, output, verdict)
            accepted = not isinstance(decision, str)
            update_span(
                span,
                output=verdict.model_dump(),
                status_message=(
                    "accepted" if verdict.valid else "rejected: " + verdict.reason[:120]
                )
                + (" -- kept with a warning" if accepted and not verdict.valid else ""),
                level=None if verdict.valid else "WARNING",
            )
        if not isinstance(decision, str):
            return decision
        if d.validation_failures > OUTPUT_RETRIES or turns_left <= 0:
            return None
        history = [*result.to_input_list(), {"role": "user", "content": decision}]


def run_openai_sdk_docgen(
    agents: SdkAgents,
    tools: DocgenTools,
    sources: list[SourceSpec],
    questions: list[Question],
    human: HumanChannel | None,
    brief: str = "",
    enhancements: Enhancements = NONE,
) -> dict[str, QuestionResult]:
    results: dict[str, QuestionResult] = {}
    for q in questions:
        d = AnswerDeps(
            tools=tools,
            sources=[s for s in sources if s.role in q["sources_required"]],
            question_id=q["id"],
            question=q["text"],
            human=human,
            brief=brief,
            enhancements=enhancements,
        )
        with question_block(q["id"], q["text"]) as span:
            error = ""
            try:
                output = answer_one(agents, d)
            except (AgentsException, OpenAIError) as exc:
                # Out of turns, an unusable reply, or the API failing after its
                # own retries: this question has no answer; the run goes on.
                output, error = None, f"{type(exc).__name__}: {str(exc)[:200]}"
            if output is None:
                error = f"{error or 'out of retries'} | last rejection: {d.last_rejection[:200]}"
                results[q["id"]] = QuestionResult(
                    q["id"], None, "skipped", "", d.human_asks, d.validation_failures, error
                )
                update_span(span, output={"outcome": "no answer", "why": error}, level="WARNING")
            else:
                results[q["id"]] = QuestionResult(
                    q["id"],
                    output.answer,
                    "answered",
                    output.reasoning_summary,
                    d.human_asks,
                    d.validation_failures,
                )
                update_span(
                    span,
                    output={
                        "outcome": "answered",
                        "answer": output.answer,
                        "rejections before acceptance": d.validation_failures,
                        "asked the human": d.human_asks,
                    },
                    status_message=f"answered after {d.validation_failures} rejection(s)",
                )
    _harmonize(agents, questions, results)
    return results


def _harmonize(
    agents: SdkAgents, questions: list[Question], results: dict[str, QuestionResult]
) -> None:
    answered = {qid: r for qid, r in results.items() if r.text is not None}
    if not answered:
        return
    answers: dict[str, Answer] = {
        qid: {"text": r.text or "", "attempts": [], "accepted_by": "validation"}
        for qid, r in answered.items()
    }
    try:
        with labelled_model_call("harmonize"):
            harmonized: Harmonized = Runner.run_sync(
                agents.harmonizer,
                harmonize_prompt(questions, answers),
                max_turns=MAX_CHECKER_TURNS,
                run_config=_RUN_CONFIG,
            ).final_output
    except (AgentsException, OpenAIError):
        return  # keep the unharmonized answers, as the other designs do
    for item in harmonized.answers:
        if item.question_id in answered:
            before = answered[item.question_id].text or ""
            answered[item.question_id].text = keep_doubt_note(before, item.text)
