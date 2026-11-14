"""The two "writer" agents: the escalation note (hybrid only -- in the pure
variant the Answerer writes it itself as ask_human's arguments) and the
harmonizer (both Pydantic variants)."""

from __future__ import annotations

from pydantic_ai import Agent
from pydantic_ai.models import Model

from ..guidance import FOCUSED_ASK
from ..nodes.retrieval import chunk_label
from ..state import Answer, Attempt, EscalationNote, Question
from .models import EscalationNoteModel, Harmonized

_ESCALATION_INSTRUCTIONS = """An automated assistant could not answer a QUESTION from the \
documents after several attempts. Write a short message to a human expert who has not seen any \
of the work: what was searched, what was actually found (quote values and document names), why \
that does not answer the question, and ONE specific question whose answer would unblock it."""

# Same editorial brief as nodes/harmonize.py's prompt, minus the hand-written
# JSON format section the typed output replaces.
_HARMONIZE_INSTRUCTIONS = """You are an editor. You harmonize a set of already-answered \
questions so the full set reads as one consistent document -- same tone, no redundant \
repetition between answers, consistent terminology.

Rewrite each answer for tone, consistency, and to remove redundancy with the OTHER answers. Do \
NOT change what any answer actually says -- every factual claim, value and unit must stay \
exactly as it is. You are editing prose, not re-answering the questions. Return one entry per \
question, keeping its id."""


def build_escalation_writer(model: Model) -> Agent[None, EscalationNoteModel]:
    return Agent(
        model,
        name="escalation_writer",
        output_type=EscalationNoteModel,
        instructions=_ESCALATION_INSTRUCTIONS,
    )


def escalation_prompt(question: str, attempts: list[Attempt], focused: bool = False) -> str:
    lines = [f"## QUESTION\n{question}\n\n## ATTEMPTS"]
    for a in attempts:
        lines.append(
            f"- searched {a['query']!r} -> answered {a['answer']!r} -> rejected: {a['reason']}"
        )
    chunks = [c for a in attempts for c in a["chunks"]][-8:]
    lines.append("\n## EVIDENCE")
    lines.extend(f"[{chunk_label(c)}] {c.chunk.text[:700]}" for c in chunks)
    if focused:
        lines.append(f"\n## HOW TO ASK\n{FOCUSED_ASK}")
    return "\n".join(lines)


def note_from(model_output: EscalationNoteModel) -> EscalationNote:
    return {
        "what_i_searched": model_output.what_i_searched,
        "what_i_found": model_output.what_i_found,
        "why_not_enough": model_output.why_not_enough,
        "question_for_human": model_output.question_for_human,
    }


def build_harmonizer(model: Model) -> Agent[None, Harmonized]:
    return Agent(
        model,
        name="harmonizer",
        output_type=Harmonized,
        instructions=_HARMONIZE_INSTRUCTIONS,
    )


def harmonize_prompt(questions: list[Question], answers: dict[str, Answer]) -> str:
    lines = []
    for q in questions:
        if q["id"] in answers:
            lines.append(
                f"- [{q['id']}] Question: {q['text']}\n  Answer: {answers[q['id']]['text']}"
            )
    return "## QUESTIONS AND ANSWERS\n" + "\n".join(lines)
