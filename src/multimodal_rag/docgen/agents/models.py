"""Typed outputs for the docgen agents.

Each class is what one agent MUST return. Pydantic AI turns the class into
the schema the model is asked to fill, validates the reply against it, and
sends a validation error back to the model to fix if it doesn't fit -- the
job docgen/validation.py and nodes/harmonize.py do by hand with a regex and
json.loads in the LangGraph variant.

Field descriptions are not documentation for us: they are sent to the model
as part of the schema, so they are written as instructions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DraftAnswer(BaseModel):
    answer: str = Field(
        description="The answer in plain prose, stating the exact values and units found and "
        "naming the documents they came from. If the documents do not contain the answer, say "
        "so plainly instead of guessing."
    )
    status: Literal["answered", "not_in_documents"] = Field(
        description="'not_in_documents' when the documents do not contain the answer."
    )
    reasoning_summary: str = Field(
        description="2-4 sentences: which searches/documents you used and how you got from the "
        "evidence to the answer (which limit applies, any unit conversion, which reading of an "
        "ambiguous question you took and why)."
    )


class Verdict(BaseModel):
    valid: bool = Field(
        description="True only if every factual claim in the ANSWER is supported by the "
        "EVIDENCE and the ANSWER addresses the QUESTION asked."
    )
    reason: str = Field(
        description="One sentence, specific enough that a retry with a different search could "
        "avoid the same mistake."
    )


class EscalationNoteModel(BaseModel):
    """Same four parts as state.EscalationNote -- a message to a human who
    has not seen any of the work so far."""

    what_i_searched: str = Field(description="Which searches / documents were tried.")
    what_i_found: str = Field(
        description="The most relevant things actually found, quoting values and document names."
    )
    why_not_enough: str = Field(
        description="Why that does not answer the question: a missing value, an ambiguity, a "
        "fact only the requester knows, conflicting sources..."
    )
    question_for_human: str = Field(
        description="ONE specific question whose answer would unblock this."
    )


class HarmonizedAnswer(BaseModel):
    question_id: str
    text: str


class Harmonized(BaseModel):
    answers: list[HarmonizedAnswer] = Field(
        description="One entry per question given, same ids, rewritten text."
    )


class TableFilter(BaseModel):
    column: str = Field(description="Column name as shown in the outline or a previous result.")
    op: Literal["=", "!=", "contains", ">", ">=", "<", "<="]
    value: str


class ClarifyOut(BaseModel):
    needs_requester_info: bool = Field(
        description="True only if the answer would differ depending on a fact about the person "
        "asking that no document could hold (their own assets, sites, agreements, plans). "
        "Not knowing WHICH document, value, test or requirement holds the answer is never a "
        "reason: finding that is the assistant's job, so answer false."
    )
    missing_fact: str = Field(default="", description="What is unknown, or empty.")
    question_for_human: str = Field(default="", description="One specific question, or empty.")
