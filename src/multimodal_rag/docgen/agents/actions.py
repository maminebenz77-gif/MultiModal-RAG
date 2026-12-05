"""What the Answerer's tools and answer check DO, free of any agent framework.

The Pydantic AI Answerer (answerer.py) and the OpenAI Agents SDK variant
(openai_sdk.py) both call these, so the comparison between them measures the
framework -- not two slightly different copies of the same rules.
"""

from __future__ import annotations

from typing import Literal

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
INSTRUCTIONS = """You answer ONE question about a set of documents, using ONLY what your tools \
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

CLARIFY_FIRST = """Before searching, decide whether the answer depends on a fact about the \
person asking that no document could hold (which of their own assets, sites, agreements or \
options they mean -- often phrased with "our", "my", "we"). If it does, call ask_human FIRST, \
explaining what you would need to know, then answer for the case they describe."""


def question_context(d: AnswerDeps) -> str:
    """The per-question part of the instructions, rebuilt before every model
    call so that a human's reply shows up as soon as it arrives."""
    parts = [
        f"QUESTION ({d.question_id}): {d.question}",
        f"Sources you may search: {', '.join(s.role for s in d.sources)}.",
    ]
    if d.brief:
        parts.insert(0, brief_section(d.brief).strip())
    if d.enhancements.answer_rules:
        parts.append(ANSWER_RULES)
    if d.enhancements.clarify_first and d.human is not None and not d.human_guidance:
        parts.append(CLARIFY_FIRST)
    if d.related_context:
        parts.append(f"Related earlier answers (for references like 'it'):\n{d.related_context}")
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


def _role_of(d: AnswerDeps, doc_id: str) -> str | None:
    for source in d.sources:
        if any(o.doc_id == doc_id for o in d.tools.outline(source)):
            return source.role
    return None


def inspect_corpus(d: AnswerDeps) -> str:
    return d.tools.inspect_corpus(d.sources, d.question_id)


def search(
    d: AnswerDeps,
    query: str,
    source: Literal["task_docs", "reference_kb"],
    doc_ids: list[str] | None = None,
) -> str:
    spec = next((s for s in d.sources if s.role == source), None)
    if spec is None:
        return f"Source '{source}' is not available for this question."
    outcome = d.tools.search(query, spec, doc_ids, d.question_id)
    d.queries.append(query)
    known = {c.chunk.chunk_id for c in d.evidence}
    d.evidence.extend(c for c in outcome.chunks if c.chunk.chunk_id not in known)
    body = (
        "\n\n".join(
            f"[{chunk_label(c)} | doc_id={c.chunk.doc_id}]\n{c.chunk.text}" for c in outcome.chunks
        )
        or "No results."
    )
    return f"{outcome.note}\n\n{body}" if outcome.note else body


def inspect_image(d: AnswerDeps, doc_id: str, question: str) -> str:
    text = d.tools.inspect_image(doc_id, question, d.sources, d.question_id)
    role = _role_of(d, doc_id)
    if role:
        d.evidence.append(as_evidence(text, doc_id, "image reading", role))  # type: ignore[arg-type]
    return text


def query_table(
    d: AnswerDeps,
    doc_id: str,
    filters: list[TableFilter],
    sort_by: str | None,
    descending: bool,
    limit: int,
) -> str:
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


def ask_human(
    d: AnswerDeps,
    what_i_searched: str,
    what_i_found: str,
    why_not_enough: str,
    question_for_human: str,
) -> str:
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


def review(d: AnswerDeps, output: DraftAnswer, verdict: Verdict) -> DraftAnswer | str:
    """What happens after the checker's verdict: the answer to keep, or the
    message to send back to the agent so it tries again."""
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
            return output.model_copy(update={"answer": unverified(output.answer, verdict.reason)})
    if d.validation_failures == MAX_SELF_VALIDATIONS and d.human_asks == 0:
        return (
            f"Rejected by the grounding check ({d.validation_failures} times): "
            f"{verdict.reason} You cannot settle this alone -- call ask_human now, "
            "explaining what you searched, what you found and why it is not enough."
            + (f" {FOCUSED_ASK}" if d.enhancements.focused_escalation else "")
        )
    return (
        f"Rejected by the grounding check: {verdict.reason} Search again "
        "differently or correct the answer."
    )
