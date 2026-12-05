"""The Answerer: one question, its own tools, its own context.

Shared by both Pydantic AI variants:
- pure Pydantic (docgen/pydantic_agent.py): the orchestrator calls it once
  per question as a sub-agent; deps.human is set, so it also gets
  ask_human and validates its own output (the output validator below).
- hybrid (docgen/hybrid_graph.py): it IS the attempt_answer node; deps.human
  is None, so ask_human is hidden and validation is left to the graph's own
  validate node, exactly where the LangGraph variant does it.

Three Pydantic AI ideas meet here:
- @agent.tool: a plain Python function the model may call. Its signature
  and docstring become the tool schema the model sees.
- prepare=: decides per run whether a tool is offered at all.
- @agent.output_validator: runs on the final typed output; raising
  ModelRetry sends the reason back to the model and lets it try again --
  the agent-native version of the graph's validate -> retry edge.
"""

from __future__ import annotations

from typing import Literal

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import Model
from pydantic_ai.tools import ToolDefinition

from . import actions
from .actions import INSTRUCTIONS, MAX_SELF_VALIDATIONS, OUTPUT_RETRIES
from .deps import AnswerDeps
from .models import DraftAnswer, TableFilter, Verdict

__all__ = ["MAX_SELF_VALIDATIONS", "OUTPUT_RETRIES", "build_answerer"]


def _only_with_human(
    ctx: RunContext[AnswerDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    return tool_def if ctx.deps.human is not None else None


def _only_with_images(
    ctx: RunContext[AnswerDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    return tool_def if ctx.deps.enhancements.image_tool else None


def _only_with_tables(
    ctx: RunContext[AnswerDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    return tool_def if ctx.deps.enhancements.table_tool else None


def build_answerer(
    model: Model, validator: Agent[None, Verdict] | None = None
) -> Agent[AnswerDeps, DraftAnswer]:
    agent: Agent[AnswerDeps, DraftAnswer] = Agent(
        model,
        name="answerer",
        deps_type=AnswerDeps,
        output_type=DraftAnswer,
        instructions=INSTRUCTIONS,
        retries={"tools": 2, "output": OUTPUT_RETRIES},
    )

    @agent.instructions
    def _question_context(ctx: RunContext[AnswerDeps]) -> str:
        return actions.question_context(ctx.deps)

    @agent.tool
    def inspect_corpus(ctx: RunContext[AnswerDeps]) -> str:
        """List the documents in your sources: doc_id, file name, type, size, section
        headings, table columns and images. Content is not included -- use search."""
        return actions.inspect_corpus(ctx.deps)

    @agent.tool
    def search(
        ctx: RunContext[AnswerDeps],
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
        return actions.search(ctx.deps, query, source, doc_ids)

    @agent.tool(prepare=_only_with_images)
    def inspect_image(ctx: RunContext[AnswerDeps], doc_id: str, question: str) -> str:
        """Ask a specific question about the images (scans, photographed tables, charts) in one
        document, read again by a vision model. Use it when a value may be printed in an image.

        Args:
            doc_id: The document holding the image (from inspect_corpus or a search result).
            question: Exactly what to read from the image.
        """
        return actions.inspect_image(ctx.deps, doc_id, question)

    @agent.tool(prepare=_only_with_tables)
    def query_table(
        ctx: RunContext[AnswerDeps],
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
        return actions.query_table(ctx.deps, doc_id, filters, sort_by, descending, limit)

    @agent.tool(prepare=_only_with_human)
    def ask_human(
        ctx: RunContext[AnswerDeps],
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
        return actions.ask_human(
            ctx.deps, what_i_searched, what_i_found, why_not_enough, question_for_human
        )

    @agent.output_validator
    async def _self_validate(ctx: RunContext[AnswerDeps], output: DraftAnswer) -> DraftAnswer:
        d = ctx.deps
        if d.human is None or validator is None:
            return output  # hybrid: the graph's validate node does this instead
        from .validator import judge  # local import: validator.py imports nothing from here

        # usage is NOT shared with the parent run: a shared RunUsage would make
        # each nested run check the CUMULATIVE request count against its own
        # default limit. Cost is metered at the model instead (usage_meter).
        verdict = await judge(
            validator,
            d.question,
            output.answer,
            d.evidence,
            brief=d.brief,
            strict=d.enhancements.strict_validator,
            hint=d.human_guidance if d.enhancements.hint_to_validator else None,
        )
        decision = actions.review(d, output, verdict)
        if isinstance(decision, str):
            raise ModelRetry(decision)
        return decision

    return agent
