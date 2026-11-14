"""The Validator: the grounding check as an agent with a typed verdict.

Same criteria as docgen/validation.py (every claim supported by the
evidence, and the question actually addressed) so the three variants are
judged by the same rule; the difference is only the mechanism -- a typed
Verdict instead of a JSON object parsed by regex.
"""

from __future__ import annotations

from pydantic_ai import Agent, RunUsage
from pydantic_ai.models import Model

from ..guidance import STRICT_VALIDATOR_RULES, brief_section, hint_section
from ..nodes.retrieval import RetrievedChunk, format_chunks
from .models import Verdict

_INSTRUCTIONS = """You are a strict grading assistant. You judge whether a generated ANSWER is \
properly grounded in the EVIDENCE, and whether it actually addresses the QUESTION asked.

The ANSWER is VALID only if both are true:
- Every factual claim it makes is supported by the EVIDENCE -- no claims the EVIDENCE doesn't \
back, no contradictions. Correct arithmetic or unit conversions of values in the EVIDENCE count \
as supported.
- It actually addresses the QUESTION asked, not something else.
An answer that honestly says the EVIDENCE does not contain the information is valid if that is \
true. If either condition fails, it is INVALID."""

MAX_EVIDENCE_CHUNKS = 40
"""The most recent unique chunks shown to the validator. Was 15 (about what
the LangGraph validator sees from its one 5+5 search) -- but an agent that
searches many times then had the evidence for its answer, found early,
pushed out of the window and was rejected for "unsupported" claims it had
in fact read. Caught in the comparison's first repeat; 40 covers almost
every run while keeping the judge prompt bounded."""


def build_validator(model: Model) -> Agent[None, Verdict]:
    return Agent(
        model,
        name="validator",
        output_type=Verdict,
        instructions=_INSTRUCTIONS,
    )


def validator_prompt(
    question: str,
    answer: str,
    evidence: list[RetrievedChunk],
    brief: str = "",
    strict: bool = False,
    hint: str | None = None,
) -> str:
    rules = f"## ADDITIONAL CHECKS\n{STRICT_VALIDATOR_RULES}\n\n" if strict else ""
    return (
        f"{brief_section(brief)}{rules}{hint_section(hint)}## QUESTION\n{question}\n\n## EVIDENCE\n"
        f"{format_chunks(evidence[-MAX_EVIDENCE_CHUNKS:])}\n\n## ANSWER\n{answer}"
    )


async def judge(
    validator: Agent[None, Verdict],
    question: str,
    answer: str,
    evidence: list[RetrievedChunk],
    usage: RunUsage | None = None,
    brief: str = "",
    strict: bool = False,
    hint: str | None = None,
) -> Verdict:
    if not evidence:
        # Same short-circuit as validation.validate_answer: nothing retrieved
        # means nothing can ground the answer, so no judge call is needed.
        return Verdict(valid=False, reason="No passages were retrieved to support this answer.")
    result = await validator.run(
        validator_prompt(question, answer, evidence, brief, strict, hint), usage=usage
    )
    return result.output


def judge_sync(
    validator: Agent[None, Verdict],
    question: str,
    answer: str,
    evidence: list[RetrievedChunk],
    brief: str = "",
    strict: bool = False,
    hint: str | None = None,
) -> Verdict:
    if not evidence:
        return Verdict(valid=False, reason="No passages were retrieved to support this answer.")
    return validator.run_sync(
        validator_prompt(question, answer, evidence, brief, strict, hint)
    ).output
