"""Variant B: docgen's answering workflow with Pydantic AI only -- no graph.

    Orchestrator agent
      tools: answer_question(question_id, related_context)
        └─► Answerer sub-agent (docgen/agents/answerer.py), a FRESH run per
            question -- its own context, so unrelated questions never see
            each other's searches. The orchestrator passes earlier answers in
            `related_context` only when it judges a question depends on them.
              tools: inspect_corpus, search, ask_human
              output validator: Validator agent -> ModelRetry (self-correction)
      output validator: every question answered, else ModelRetry
    then: Harmonizer agent (the same tone pass the graph variants run)

What the graph did with edges, this does with agent mechanisms: the retry
loop is ModelRetry from an output validator; escalation is a tool the
Answerer may call whenever it decides to (not only after N failures); the
"all questions done" check is the orchestrator's own output validator.

What this variant deliberately does NOT have, and the comparison should
count against it: no checkpointing. ask_human here blocks on a callable;
pausing for minutes and surviving a process restart (what LangGraph's
interrupt() + SqliteSaver give the other two variants) would need
Pydantic AI's deferred tools plus our own persistence, or a durable
execution backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models import Model

from ..tracing import update_span
from .agents import DocgenAgents
from .agents.deps import AnswerDeps, HumanChannel
from .agents.writers import harmonize_prompt
from .enhancements import NONE, Enhancements
from .guidance import keep_doubt_note
from .node_tracing import question_block
from .sources import SourceSpec
from .state import Answer, Question
from .tools import DocgenTools


@dataclass
class QuestionResult:
    question_id: str
    text: str | None
    status: Literal["answered", "skipped"]
    reasoning_summary: str = ""
    human_asks: int = 0
    validation_failures: int = 0
    error: str = ""


@dataclass
class OrchestratorDeps:
    agents: DocgenAgents
    tools: DocgenTools
    sources: list[SourceSpec]
    questions: list[Question]
    human: HumanChannel | None
    results: dict[str, QuestionResult] = field(default_factory=dict)
    brief: str = ""
    enhancements: Enhancements = NONE


_INSTRUCTIONS = """You coordinate answering a list of questions about one document set. For \
EACH question, call answer_question exactly once, in the order given; a sub-agent with its own \
fresh context answers it and returns its answer to you.

If a question depends on or refers to an earlier one ("it", "that batch", "the same limit"), \
pass the relevant earlier answers in related_context. Otherwise leave related_context empty -- \
unrelated context only distracts the sub-agent.

When every question has been answered, reply with a one-line summary."""


def build_orchestrator(model: Model) -> Agent[OrchestratorDeps, str]:
    agent: Agent[OrchestratorDeps, str] = Agent(
        model,
        name="orchestrator",
        deps_type=OrchestratorDeps,
        output_type=str,
        instructions=_INSTRUCTIONS,
        # One question at a time, like the graph variants -- otherwise a
        # later question could start before an earlier answer it depends on
        # exists to be passed as related_context.
        model_settings={"parallel_tool_calls": False},
    )

    @agent.instructions
    def _question_list(ctx: RunContext[OrchestratorDeps]) -> str:
        return "QUESTIONS:\n" + "\n".join(f"- {q['id']}: {q['text']}" for q in ctx.deps.questions)

    @agent.tool
    async def answer_question(
        ctx: RunContext[OrchestratorDeps], question_id: str, related_context: str = ""
    ) -> str:
        """Have a sub-agent answer one question from the documents.

        Args:
            question_id: The id of the question to answer.
            related_context: Earlier answers this question depends on, or empty.
        """
        d = ctx.deps
        question = next((q for q in d.questions if q["id"] == question_id), None)
        if question is None:
            return f"Unknown question_id {question_id!r}."
        if question_id in d.results:
            return f"{question_id} was already answered: {d.results[question_id].text}"
        deps = AnswerDeps(
            tools=d.tools,
            sources=[s for s in d.sources if s.role in question["sources_required"]],
            question_id=question_id,
            question=question["text"],
            related_context=related_context,
            human=d.human,
            brief=d.brief,
            enhancements=d.enhancements,
        )
        with question_block(question_id, question["text"]) as span:
            try:
                result = await d.agents.answerer.run("Answer the question.", deps=deps)
            except (UnexpectedModelBehavior, UsageLimitExceeded, ModelAPIError) as exc:
                # Out of retries (or the API kept failing after its own retries):
                # the equivalent of the graph's question ending escalated-then-
                # skipped -- no validated answer exists.
                d.results[question_id] = QuestionResult(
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
            d.results[question_id] = QuestionResult(
                question_id,
                result.output.answer,
                "answered",
                result.output.reasoning_summary,
                deps.human_asks,
                deps.validation_failures,
            )
            update_span(
                span,
                output={
                    "outcome": "answered",
                    "answer": result.output.answer,
                    "how it got there": result.output.reasoning_summary,
                    "rejections before acceptance": deps.validation_failures,
                    "asked the human": deps.human_asks,
                },
                status_message=f"answered after {deps.validation_failures} rejection(s)",
            )
        return f"{question_id} answer: {result.output.answer}"

    @agent.output_validator
    def _all_answered(ctx: RunContext[OrchestratorDeps], output: str) -> str:
        missing = [q["id"] for q in ctx.deps.questions if q["id"] not in ctx.deps.results]
        if missing:
            raise ModelRetry(f"Not finished: call answer_question for {', '.join(missing)}.")
        return output

    return agent


def run_pydantic_docgen(
    agents: DocgenAgents,
    orchestrator: Agent[OrchestratorDeps, str],
    tools: DocgenTools,
    sources: list[SourceSpec],
    questions: list[Question],
    human: HumanChannel | None,
    brief: str = "",
    enhancements: Enhancements = NONE,
) -> dict[str, QuestionResult]:
    deps = OrchestratorDeps(
        agents, tools, sources, questions, human, brief=brief, enhancements=enhancements
    )
    orchestrator.run_sync("Answer every question.", deps=deps)

    answered = {qid: r for qid, r in deps.results.items() if r.text is not None}
    if answered:
        answers: dict[str, Answer] = {
            qid: {"text": r.text or "", "attempts": [], "accepted_by": "validation"}
            for qid, r in answered.items()
        }
        try:
            harmonized = agents.harmonizer.run_sync(harmonize_prompt(questions, answers)).output
            for item in harmonized.answers:
                if item.question_id in answered:
                    before = answered[item.question_id].text or ""
                    answered[item.question_id].text = keep_doubt_note(before, item.text)
        except (UnexpectedModelBehavior, UsageLimitExceeded):
            pass  # fail soft and keep the unharmonized answers, as the graph does
    return deps.results
