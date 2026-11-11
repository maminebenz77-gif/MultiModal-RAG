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

from ..nodes.retrieval import chunk_label
from .deps import AnswerDeps
from .models import DraftAnswer, Verdict

MAX_SELF_VALIDATIONS = 3
"""Rejections before the agent is told to ask the human -- the same budget
as the LangGraph variant's max_retries."""

OUTPUT_RETRIES = 7
"""3 rejections, the ask-the-human nudge, then 3 more after the human
replied -- mirrors the graph's 3 attempts, escalate, 3 fresh attempts."""

_INSTRUCTIONS = """You answer ONE question about technical documents (aviation fuel and turbine \
oil qualification dossiers, and the reference specifications they are checked against), using \
ONLY what your tools return. Never use outside knowledge and never guess a value.

How to work:
- If you are unsure which documents exist, call inspect_corpus: it lists every document with \
its doc_id, type, sections and table columns. Pass doc_ids to search to look inside specific \
documents (a scanned certificate, a log workbook, the additive register...).
- search the 'task_docs' source for the batch/lot being examined and the 'reference_kb' \
source for specification limits, approval lists and registers.
- Search several times with different specific terms when the first results don't contain \
the answer. Values can hide in tables, scanned images or large spreadsheets.
- Apply rules exactly as the documents state them (conditional limits, engine-variant limits, \
which revision is current) and convert units when needed.
- If the documents genuinely do not contain the answer, say so (status 'not_in_documents').
- Name the documents your values come from."""


def _only_with_human(
    ctx: RunContext[AnswerDeps], tool_def: ToolDefinition
) -> ToolDefinition | None:
    return tool_def if ctx.deps.human is not None else None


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
        if d.related_context:
            parts.append(
                f"Related earlier answers (for references like 'it'):\n{d.related_context}"
            )
        if d.human_guidance:
            parts.append(f"GUIDANCE FROM A HUMAN (follow it): {d.human_guidance}")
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
        verdict = await judge(validator, d.question, output.answer, d.evidence)
        if verdict.valid:
            return output
        d.validation_failures += 1
        d.last_rejection = verdict.reason
        if d.validation_failures == MAX_SELF_VALIDATIONS and d.human_asks == 0:
            raise ModelRetry(
                f"Rejected by the grounding check ({d.validation_failures} times): "
                f"{verdict.reason} You cannot settle this alone -- call ask_human now, "
                "explaining what you searched, what you found and why it is not enough."
            )
        raise ModelRetry(
            f"Rejected by the grounding check: {verdict.reason} Search again "
            "differently or correct the answer."
        )

    return agent
