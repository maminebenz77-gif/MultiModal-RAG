"""Pydantic AI agents shared by the pure-Pydantic and hybrid docgen variants.

build_agents() constructs all of them around ONE model, so a test can hand in
Pydantic AI's TestModel/FunctionModel and the comparison hands in the real
configured model (providers/factory.py's get_pydantic_ai_model) -- the same
injection pattern build_graph(llm=...) already uses for the LangGraph
variant.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic_ai import Agent
from pydantic_ai.models import Model

from ..guidance import CLARIFY_PROMPT
from .answerer import build_answerer
from .deps import AnswerDeps
from .models import ClarifyOut, DraftAnswer, EscalationNoteModel, Harmonized, Verdict
from .validator import build_validator
from .writers import build_escalation_writer, build_harmonizer


@dataclass
class DocgenAgents:
    model: Model
    answerer: Agent[AnswerDeps, DraftAnswer]
    validator: Agent[None, Verdict]
    escalation_writer: Agent[None, EscalationNoteModel]
    harmonizer: Agent[None, Harmonized]
    clarifier: Agent[None, ClarifyOut]


# The same decision text the graph design's clarify step uses, minus its
# hand-written JSON format (the typed ClarifyOut replaces it).
CLARIFY_INSTRUCTIONS = CLARIFY_PROMPT.split("{{brief}}")[0].strip()


def build_agents(model: Model | None = None) -> DocgenAgents:
    if model is None:
        from ...providers.factory import get_pydantic_ai_model
        from ...tracing import enable_pydantic_ai_instrumentation

        model = get_pydantic_ai_model()
        enable_pydantic_ai_instrumentation()
    validator = build_validator(model)
    return DocgenAgents(
        model=model,
        answerer=build_answerer(model, validator),
        validator=validator,
        escalation_writer=build_escalation_writer(model),
        harmonizer=build_harmonizer(model),
        clarifier=Agent(
            model, name="clarifier", output_type=ClarifyOut, instructions=CLARIFY_INSTRUCTIONS
        ),
    )
