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

from ..guidance import (
    ANSWER_RULES,
    FOCUSED_ASK,
    GUIDED_ANSWER,
    GUIDED_PLAN,
    brief_section,
    unverified,
)
from ..nodes.retrieval import chunk_label
from ..table_query import Filter
from ..tools import as_evidence
from .deps import AnswerDeps
from .models import DraftAnswer, TableFilter, Verdict

MAX_SELF_VALIDATIONS = 3
"""Rejections before the agent is told to ask the human -- the same budget
as the LangGraph variant's max_retries."""

OUTPUT_RETRIES = 7
"""3 rejections, the ask-the-human nudge, then 3 more after the human
replied -- mirrors the graph's 3 attempts, escalate, 3 fresh attempts."""

# Domain-free on purpose: the first round's version named the field it was
# tested on, which the LangGraph design's prompts never did -- an unfair
# head start, and wrong for a tool meant for any document set. The domain
# now comes only from the user's brief (deps.brief).
_INSTRUCTIONS = """You answer ONE question about a set of documents, using ONLY what your tools \
return. Never use outside knowledge and never guess a value.

How to work:
- If you are unsure which documents exist, call inspect_corpus: it lists every document with \
its doc_id, type, sections, table columns and images. Pass doc_ids to search to look inside \
specific documents.
- The 'task_docs' source holds the documents being examined; 'reference_kb' holds the \
requirements and reference documents they are checked against.
- Search several times with different specific terms when the first results don't contain \
the answer. Values can hide in tables, scanned images or large spreadsheets.
- Apply rules exactly as the documents state them -- conditions, categories, which revision \
is current -- and convert units when needed.
- If the documents genuinely do not contain the answer, say so (status 'not_in_documents').
- Name the documents your values come from."""

_CLARIFY_FIRST = """Before searching, decide whether the answer depends on a fact about the \
person asking that no document could hold (which of their own assets, sites, agreements or \
options they mean -- often phrased with "our", "my", "we"). If it does, call ask_human FIRST, \
explaining what you would need to know, then answer for the case they describe."""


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


def _role_of(deps: AnswerDeps, doc_id: str) -> str | None:
    for source in deps.sources:
        if any(o.doc_id == doc_id for o in deps.tools.outline(source)):
            return source.role
    return None


def build_answerer(
    model: Model, validator: Agent[None, Verdict] | None = None
) -> Agent[AnswerDeps, DraftAnswer]:
    agent: Agent[AnswerDeps, DraftAnswer] = Agent(
        model,
        name="answerer",
        deps_type=AnswerDeps,
        output_type=DraftAnswer,
        instructions=_INSTRUCTIONS,
        retries={"tools": 2, "output": OUTPUT_RETRIES},
    )

    @agent.instructions
    def _question_context(ctx: RunContext[AnswerDeps]) -> str:
        d = ctx.deps
        parts = [
            f"QUESTION ({d.question_id}): {d.question}",
            f"Sources you may search: {', '.join(s.role for s in d.sources)}.",
        ]
        if d.brief:
            parts.insert(0, brief_section(d.brief).strip())
        if d.enhancements.answer_rules:
            parts.append(ANSWER_RULES)
        if d.enhancements.clarify_first and d.human is not None and not d.human_guidance:
            parts.append(_CLARIFY_FIRST)
        if d.related_context:
            parts.append(
                f"Related earlier answers (for references like 'it'):\n{d.related_context}"
            )
        if d.human_guidance:
            parts.append(f"GUIDANCE FROM A HUMAN (follow it): {d.human_guidance}")
            if d.enhancements.guided_search:
                parts.append(GUIDED_PLAN + "\n" + GUIDED_ANSWER)
        if d.attempts:
            parts.append(
                "Previous attempts were REJECTED -- do not repeat them:\n"
                + "\n".join(
                    f"- searched {a['query']!r}, answered {a['answer']!r}: {a['reason']}"
                    for a in d.attempts
                )
            )
        return "\n\n".join(parts)

    @agent.tool
    def inspect_corpus(ctx: RunContext[AnswerDeps]) -> str:
        """List the documents in your sources: doc_id, file name, type, size, section
        headings, table columns and images. Content is not included -- use search."""
        return ctx.deps.tools.inspect_corpus(ctx.deps.sources, ctx.deps.question_id)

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
        spec = next((s for s in ctx.deps.sources if s.role == source), None)
        if spec is None:
            return f"Source '{source}' is not available for this question."
        outcome = ctx.deps.tools.search(query, spec, doc_ids, ctx.deps.question_id)
        ctx.deps.queries.append(query)
        known = {c.chunk.chunk_id for c in ctx.deps.evidence}
        ctx.deps.evidence.extend(c for c in outcome.chunks if c.chunk.chunk_id not in known)
        body = (
            "\n\n".join(
                f"[{chunk_label(c)} | doc_id={c.chunk.doc_id}]\n{c.chunk.text}"
                for c in outcome.chunks
            )
            or "No results."
        )
        return f"{outcome.note}\n\n{body}" if outcome.note else body

    @agent.tool(prepare=_only_with_images)
    def inspect_image(ctx: RunContext[AnswerDeps], doc_id: str, question: str) -> str:
        """Ask a specific question about the images (scans, photographed tables, charts) in one
        document, read again by a vision model. Use it when a value may be printed in an image.

        Args:
            doc_id: The document holding the image (from inspect_corpus or a search result).
            question: Exactly what to read from the image.
        """
        d = ctx.deps
        text = d.tools.inspect_image(doc_id, question, d.sources, d.question_id)
        role = _role_of(d, doc_id)
        if role:
            d.evidence.append(as_evidence(text, doc_id, "image reading", role))  # type: ignore[arg-type]
        return text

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
        d = ctx.deps
        text = d.tools.query_table(
            doc_id,
            [Filter(f.column, f.op, f.value) for f in filters],
            sort_by,
            descending,
            limit,
            d.sources,
            d.question_id,
        )
        role = _role_of(d, doc_id)
        if role:
            d.evidence.append(as_evidence(text, doc_id, "table query", role))  # type: ignore[arg-type]
        return text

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
        d = ctx.deps
        assert d.human is not None
        d.human_asks += 1
        reply = d.human.ask(
            d.question_id,
            d.question,
            {
                "what_i_searched": what_i_searched,
                "what_i_found": what_i_found,
                "why_not_enough": why_not_enough,
                "question_for_human": question_for_human,
            },
        )
        if reply.action == "skip":
            return (
                "The human has no further information. Give your best honest answer from "
                "the documents, stating clearly what could not be determined."
            )
        d.human_guidance = reply.text
        if d.enhancements.guided_search:
            return f"The human replied: {reply.text}\n\n{GUIDED_PLAN}\n{GUIDED_ANSWER}"
        return f"The human replied: {reply.text}"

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
        if verdict.valid:
            return output
        d.validation_failures += 1
        d.last_rejection = verdict.reason
        if d.human_guidance:
            d.failures_after_hint += 1
            if d.enhancements.answer_after_hint and d.failures_after_hint >= MAX_SELF_VALIDATIONS:
                # Same rule as the graphs' out_of_retries_after_hint: the person
                # already replied, so asking again only ends in no answer.
                d.kept_unverified = True
                return output.model_copy(
                    update={"answer": unverified(output.answer, verdict.reason)}
                )
        if d.validation_failures == MAX_SELF_VALIDATIONS and d.human_asks == 0:
            raise ModelRetry(
                f"Rejected by the grounding check ({d.validation_failures} times): "
                f"{verdict.reason} You cannot settle this alone -- call ask_human now, "
                "explaining what you searched, what you found and why it is not enough."
                + (f" {FOCUSED_ASK}" if d.enhancements.focused_escalation else "")
            )
        raise ModelRetry(
            f"Rejected by the grounding check: {verdict.reason} Search again "
            "differently or correct the answer."
        )

    return agent
