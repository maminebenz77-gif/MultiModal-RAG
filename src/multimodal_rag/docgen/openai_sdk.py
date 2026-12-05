"""Variant D: design B (pydantic_agent.py), rebuilt on the OpenAI Agents SDK.

    Orchestrator agent
      tools: answer_question(question_id, related_context)
        └─► Answerer sub-agent, a FRESH run per question
              tools: inspect_corpus, search, inspect_image, query_table, ask_human,
                     final_result (hands in the answer; runs the checker)
      after the run: every question answered, else one retry
    then: Harmonizer agent

A copy of B, so the only thing B against D measures is the framework. It
copies what B sends to OpenAI, checked request by request in
tests/docgen/test_openai_sdk.py:
- Instructions, tool descriptions, rejection messages and the
  accept/retry/ask rule are B's own code (agents/actions.py).
- Structured answers are handed in by calling a `final_result` tool, with
  tool_choice "required" -- Pydantic AI's default ("tool output"). The SDK's
  own default (a JSON reply, no tool) let the first version of D answer
  straight away instead of asking the person.
- The per-question instructions are a second system message, rebuilt before
  every model call (RunConfig.call_model_input_filter), so a person's reply
  shows up at once -- Pydantic AI's @agent.instructions.
- A rejection comes back as the final_result tool's reply, ending "Fix the
  errors and try again." -- Pydantic AI's ModelRetry.

Like B, no checkpointing: ask_human blocks on a callable.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from agents import (
    Agent,
    FunctionTool,
    FunctionToolResult,
    ModelSettings,
    RunConfig,
    RunContextWrapper,
    Runner,
    ToolsToFinalOutputResult,
    function_tool,
)
from agents.exceptions import AgentsException, ModelBehaviorError
from agents.function_schema import function_schema
from agents.models.interface import Model
from agents.run_config import CallModelData, ModelInputData
from agents.strict_schema import ensure_strict_json_schema
from agents.tool_context import ToolContext
from openai import OpenAIError
from pydantic import BaseModel, ValidationError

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
from .pydantic_agent import _INSTRUCTIONS as ORCHESTRATOR_INSTRUCTIONS
from .pydantic_agent import QuestionResult
from .sources import SourceSpec
from .state import Answer, Question
from .tools import DocgenTools

MAX_TURNS = 50
"""Model calls per run -- Pydantic AI's default request limit, which B runs
with. The SDK's own default (10) would cut off runs B is allowed to finish."""

TOOL_RETRIES = 2
"""Badly formed calls to one tool before the run fails -- B's retries["tools"]."""

STRUCTURED_RETRIES = 1
"""Badly formed final answers before a checker/harmonizer run fails --
Pydantic AI's default output retries for B's validator and harmonizer."""

RETRY_SUFFIX = "\n\nFix the errors and try again."
"""What Pydantic AI appends to every retry message (messages.RetryPromptPart)."""

FINAL_TOOL = "final_result"
FINAL_DESCRIPTION = "The final response which ends this conversation"


# ----------------------------------------------------------------- contexts


@dataclass
class _Box:
    """Context of a checker/harmonizer run: where final_result leaves the answer."""

    value: Any = None
    settled: bool = False
    failures: int = 0


@dataclass
class SdkAnswerDeps(AnswerDeps):
    agents: SdkAgents | None = None
    value: DraftAnswer | None = None
    settled: bool = False
    tool_failures: dict[str, int] = field(default_factory=dict)


@dataclass
class OrchestratorCtx:
    agents: SdkAgents
    tools: DocgenTools
    sources: list[SourceSpec]
    questions: list[Question]
    human: HumanChannel | None
    results: dict[str, QuestionResult] = field(default_factory=dict)
    brief: str = ""
    enhancements: Enhancements = NONE


# ------------------------------------------------------------ final_result


def _final_schema(model: type[BaseModel]) -> dict[str, Any]:
    return ensure_strict_json_schema(model.model_json_schema())


def _settled(
    ctx: RunContextWrapper[Any], results: list[FunctionToolResult]
) -> ToolsToFinalOutputResult:
    """Ends a run once final_result has settled it; any other tool reply goes
    back to the model (Pydantic AI's run loop does the same)."""
    box = ctx.context
    if box.settled:
        return ToolsToFinalOutputResult(is_final_output=True, final_output=box.value)
    return ToolsToFinalOutputResult(is_final_output=False)


def _boxed_final(model: type[BaseModel]) -> FunctionTool:
    """final_result for a checker/harmonizer: parse, or ask for a fix once."""

    async def invoke(ctx: ToolContext[Any], args: str) -> str:
        box: _Box = ctx.context
        try:
            box.value = model.model_validate_json(args)
        except ValidationError as exc:
            box.failures += 1
            if box.failures > STRUCTURED_RETRIES:
                raise ModelBehaviorError(f"{FINAL_TOOL} invalid {box.failures} times") from exc
            return f"{exc}{RETRY_SUFFIX}"
        box.settled = True
        return "Final result processed."

    return FunctionTool(
        name=FINAL_TOOL,
        description=FINAL_DESCRIPTION,
        params_json_schema=_final_schema(model),
        on_invoke_tool=invoke,
        strict_json_schema=True,
    )


async def _answer_final(ctx: ToolContext[Any], args: str) -> str:
    """The Answerer's final_result: run the checker on the draft, then keep
    it or send the reason back -- B's output validator (answerer.py)."""
    d: SdkAnswerDeps = ctx.context
    assert d.agents is not None
    try:
        output = DraftAnswer.model_validate_json(args)
    except ValidationError as exc:
        return _bad_call(d, FINAL_TOOL, f"{exc}")
    with traced_span("check", input={"answer": output.answer}) as span:
        verdict = await _check(d.agents, d, output)
        decision = actions.review(d, output, verdict)
        kept = not isinstance(decision, str)
        update_span(
            span,
            output=verdict.model_dump(),
            status_message=("accepted" if verdict.valid else "rejected: " + verdict.reason[:120])
            + (" -- kept with a warning" if kept and not verdict.valid else ""),
            level=None if verdict.valid else "WARNING",
        )
    if not isinstance(decision, str):
        d.value, d.settled = decision, True
        return "Final result processed."
    if d.validation_failures > OUTPUT_RETRIES:
        # Pydantic AI raises once a run has used up its output retries.
        raise ModelBehaviorError(
            f"Exceeded maximum retries ({OUTPUT_RETRIES}) for output validation"
        )
    return decision + RETRY_SUFFIX


def _bad_call(d: SdkAnswerDeps, tool: str, error: str) -> str:
    d.tool_failures[tool] = d.tool_failures.get(tool, 0) + 1
    if d.tool_failures[tool] > TOOL_RETRIES:
        raise ModelBehaviorError(f"Tool '{tool}' exceeded max retries count of {TOOL_RETRIES}")
    return error + RETRY_SUFFIX


ANSWER_FINAL = FunctionTool(
    name=FINAL_TOOL,
    description=FINAL_DESCRIPTION,
    params_json_schema=_final_schema(DraftAnswer),
    on_invoke_tool=_answer_final,
    strict_json_schema=True,
)


# ---------------------------------------------------------- answerer tools

Ctx = RunContextWrapper[SdkAnswerDeps]


RAW: dict[str, Callable[..., Any]] = {}
"""The plain functions behind the tools, to re-check bad arguments."""


def _raw(fn: Callable[..., Any]) -> Callable[..., Any]:
    RAW[fn.__name__] = fn
    return fn


def _traced(d: SdkAnswerDeps, name: str, args: dict[str, Any], text: str) -> str:
    # A call that worked clears that tool's failures, as Pydantic AI does: only
    # failures in a row use up its retries.
    d.tool_failures.pop(name, None)
    with traced_span(name, as_type="tool", input=args) as span:
        update_span(span, output=text, status_message=text.splitlines()[0] if text else "empty")
    return text


def _tool_error(ctx: RunContextWrapper[Any], error: Exception) -> str:
    """Arguments that don't fit the tool: say what was wrong, as Pydantic AI
    does, up to TOOL_RETRIES times in a row. Any other failure inside a tool
    ends the question, as it does in B."""
    name = getattr(ctx, "tool_name", "")
    if not (isinstance(error, ModelBehaviorError) and str(error).startswith("Invalid JSON input")):
        raise error
    return _bad_call(
        ctx.context, name, _validation_message(name, getattr(ctx, "tool_arguments", ""))
    )


def _validation_message(name: str, raw_args: str) -> str:
    """Pydantic AI's wording for bad tool arguments. The SDK hides the details
    on purpose (it does not log tool data); without them the model cannot fix
    the call, and repeats it."""
    model = function_schema(RAW[name]).params_pydantic_model
    try:
        model.model_validate_json(raw_args or "{}")
    except ValidationError as exc:
        errors = [{k: v for k, v in e.items() if k != "ctx"} for e in exc.errors(include_url=False)]
        plural = "s" if len(errors) != 1 else ""
        details = json.dumps(errors, indent=2, ensure_ascii=False, default=str)
        return f"{len(errors)} validation error{plural}:\n```json\n{details}\n```"
    return f"Invalid JSON input for tool {name}"


@function_tool(strict_mode=False, failure_error_function=_tool_error)
@_raw
def inspect_corpus(ctx: Ctx) -> str:
    """List the documents in your sources: doc_id, file name, type, size, section
    headings, table columns and images. Content is not included -- use search."""
    return _traced(ctx.context, "inspect_corpus", {}, actions.inspect_corpus(ctx.context))


@function_tool(strict_mode=False, failure_error_function=_tool_error)
@_raw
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
    text = actions.search(ctx.context, query, source, doc_ids)
    return _traced(
        ctx.context, "search", {"query": query, "source": source, "doc_ids": doc_ids}, text
    )


@function_tool(
    failure_error_function=_tool_error,
    is_enabled=lambda ctx, agent: ctx.context.enhancements.image_tool,
)
@_raw
def inspect_image(ctx: Ctx, doc_id: str, question: str) -> str:
    """Ask a specific question about the images (scans, photographed tables, charts) in one
    document, read again by a vision model. Use it when a value may be printed in an image.

    Args:
        doc_id: The document holding the image (from inspect_corpus or a search result).
        question: Exactly what to read from the image.
    """
    text = actions.inspect_image(ctx.context, doc_id, question)
    return _traced(ctx.context, "inspect_image", {"doc_id": doc_id, "question": question}, text)


@function_tool(
    strict_mode=False,
    failure_error_function=_tool_error,
    is_enabled=lambda ctx, agent: ctx.context.enhancements.table_tool,
)
@_raw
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
    text = actions.query_table(ctx.context, doc_id, filters, sort_by, descending, limit)
    args = {
        "doc_id": doc_id,
        "filters": [f.model_dump() for f in filters],
        "sort_by": sort_by,
        "descending": descending,
        "limit": limit,
    }
    return _traced(ctx.context, "query_table", args, text)


@function_tool(
    failure_error_function=_tool_error,
    is_enabled=lambda ctx, agent: ctx.context.human is not None,
)
@_raw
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
    text = actions.ask_human(
        ctx.context, what_i_searched, what_i_found, why_not_enough, question_for_human
    )
    return _traced(ctx.context, "ask_human", {"question": question_for_human}, text)


TOOLS: list[FunctionTool] = [inspect_corpus, search, inspect_image, query_table, ask_human]


# ---------------------------------------------------------- orchestrator


@function_tool(strict_mode=False)
async def answer_question(
    ctx: RunContextWrapper[OrchestratorCtx], question_id: str, related_context: str = ""
) -> str:
    """Have a sub-agent answer one question from the documents.

    Args:
        question_id: The id of the question to answer.
        related_context: Earlier answers this question depends on, or empty.
    """
    o = ctx.context
    question = next((q for q in o.questions if q["id"] == question_id), None)
    if question is None:
        return f"Unknown question_id {question_id!r}."
    if question_id in o.results:
        return f"{question_id} was already answered: {o.results[question_id].text}"
    deps = SdkAnswerDeps(
        tools=o.tools,
        sources=[s for s in o.sources if s.role in question["sources_required"]],
        question_id=question_id,
        question=question["text"],
        related_context=related_context,
        human=o.human,
        brief=o.brief,
        enhancements=o.enhancements,
        agents=o.agents,
    )
    with question_block(question_id, question["text"]) as span:
        try:
            with labelled_model_call("answerer"):
                await Runner.run(
                    o.agents.answerer,
                    "Answer the question.",
                    context=deps,
                    max_turns=MAX_TURNS,
                    run_config=_run_config(),
                )
            # Read from where final_result put it: the run's own final_output
            # is the tool's reply text, not the answer.
            output = deps.value
            if output is None:
                raise ModelBehaviorError("The run ended without a final_result")
        except (AgentsException, OpenAIError) as exc:
            # Same as B: out of retries (or the API kept failing) -> no answer.
            o.results[question_id] = QuestionResult(
                question_id,
                None,
                "skipped",
                human_asks=deps.human_asks,
                validation_failures=deps.validation_failures,
                error=f"{str(exc)[:200]} | last rejection: {deps.last_rejection[:200]}",
            )
            update_span(
                span,
                output={
                    "outcome": "no answer",
                    "rejections": deps.validation_failures,
                    "last rejection": deps.last_rejection,
                    "asked the human": deps.human_asks,
                },
                level="WARNING",
                status_message="no answer: " + deps.last_rejection[:120],
            )
            return f"{question_id}: no validated answer could be produced."
        o.results[question_id] = QuestionResult(
            question_id,
            output.answer,
            "answered",
            output.reasoning_summary,
            deps.human_asks,
            deps.validation_failures,
        )
        update_span(
            span,
            output={
                "outcome": "answered",
                "answer": output.answer,
                "how it got there": output.reasoning_summary,
                "rejections before acceptance": deps.validation_failures,
                "asked the human": deps.human_asks,
            },
            status_message=f"answered after {deps.validation_failures} rejection(s)",
        )
    return f"{question_id} answer: {output.answer}"


# ----------------------------------------------------------------- agents


def _second_system_message(data: CallModelData[Any]) -> ModelInputData:
    """Pydantic AI sends an agent's static and dynamic instructions as two
    system messages, the dynamic one rebuilt before every request. Done here
    for what is SENT only; the run's own history is left untouched."""
    ctx = data.context
    if isinstance(ctx, SdkAnswerDeps):
        dynamic = actions.question_context(ctx)
    elif isinstance(ctx, OrchestratorCtx):
        dynamic = "QUESTIONS:\n" + "\n".join(f"- {q['id']}: {q['text']}" for q in ctx.questions)
    else:
        return data.model_data
    system = {"role": "system", "content": dynamic}
    return ModelInputData(
        input=[system, *data.model_data.input],  # type: ignore[list-item]
        instructions=data.model_data.instructions,
    )


def _run_config() -> RunConfig:
    # The SDK uploads traces to OpenAI's dashboard by default; ours go to
    # Langfuse only, like every other design.
    return RunConfig(tracing_disabled=True, call_model_input_filter=_second_system_message)


class SdkAgents:
    def __init__(self, model: Model, temperature: float | None = None) -> None:
        def structured(name: str, instructions: str, out: type[BaseModel]) -> Agent[Any]:
            return Agent(
                name=name,
                model=model,
                model_settings=ModelSettings(temperature=temperature, tool_choice="required"),
                instructions=instructions,
                tools=[_boxed_final(out)],
                tool_use_behavior=_settled,
                reset_tool_choice=False,
            )

        self.answerer: Agent[SdkAnswerDeps] = Agent(
            name="answerer",
            model=model,
            model_settings=ModelSettings(temperature=temperature, tool_choice="required"),
            instructions=actions.INSTRUCTIONS,
            tools=[*TOOLS, ANSWER_FINAL],
            tool_use_behavior=_settled,
            # Pydantic AI keeps tool_choice "required" for the whole run; the
            # SDK would otherwise relax it to "auto" after the first tool call.
            reset_tool_choice=False,
        )
        self.checker = structured("validator", CHECKER_INSTRUCTIONS, Verdict)
        self.harmonizer = structured("harmonizer", HARMONIZE_INSTRUCTIONS, Harmonized)
        self.orchestrator: Agent[OrchestratorCtx] = Agent(
            name="orchestrator",
            model=model,
            model_settings=ModelSettings(
                temperature=temperature, tool_choice="auto", parallel_tool_calls=False
            ),
            instructions=ORCHESTRATOR_INSTRUCTIONS,
            tools=[answer_question],
            reset_tool_choice=False,
        )


async def _structured(agent: Agent[Any], prompt: str) -> Any:
    box = _Box()
    await Runner.run(agent, prompt, context=box, max_turns=MAX_TURNS, run_config=_run_config())
    if not box.settled:
        raise ModelBehaviorError(f"{agent.name} ended without a final_result")
    return box.value


async def _check(agents: SdkAgents, d: AnswerDeps, output: DraftAnswer) -> Verdict:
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
        verdict: Verdict = await _structured(agents.checker, prompt)
    return verdict


# ---------------------------------------------------------------- the run


def run_openai_sdk_docgen(
    agents: SdkAgents,
    tools: DocgenTools,
    sources: list[SourceSpec],
    questions: list[Question],
    human: HumanChannel | None,
    brief: str = "",
    enhancements: Enhancements = NONE,
) -> dict[str, QuestionResult]:
    ctx = OrchestratorCtx(
        agents, tools, sources, questions, human, brief=brief, enhancements=enhancements
    )
    with labelled_model_call("orchestrator"):
        result = Runner.run_sync(
            agents.orchestrator,
            "Answer every question.",
            context=ctx,
            max_turns=MAX_TURNS,
            run_config=_run_config(),
        )
        missing = [q["id"] for q in questions if q["id"] not in ctx.results]
        if missing:
            # B's orchestrator output validator, retried once (Pydantic AI's default).
            feedback = f"Not finished: call answer_question for {', '.join(missing)}."
            Runner.run_sync(
                agents.orchestrator,
                [
                    *result.to_input_list(),
                    {"role": "user", "content": f"Validation feedback:\n{feedback}{RETRY_SUFFIX}"},
                ],
                context=ctx,
                max_turns=MAX_TURNS,
                run_config=_run_config(),
            )
    _harmonize(agents, questions, ctx.results)
    return ctx.results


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
            harmonized: Harmonized = asyncio.run(
                _structured(agents.harmonizer, harmonize_prompt(questions, answers))
            )
    except (AgentsException, OpenAIError):
        return  # keep the unharmonized answers, as B does
    for item in harmonized.answers:
        if item.question_id in answered:
            before = answered[item.question_id].text or ""
            answered[item.question_id].text = keep_doubt_note(before, item.text)
