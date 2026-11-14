"""What an agent run is handed: its dependencies ("deps").

In Pydantic AI, every tool and validator receives a RunContext whose
`.deps` is the object passed to `agent.run(..., deps=...)`. That is how a
tool reaches the search backend, the question being worked on, or the
human, without globals and without the model ever seeing those objects --
the model only sees tool names, parameters and returned text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..enhancements import NONE, Enhancements
from ..nodes.retrieval import RetrievedChunk
from ..sources import SourceSpec
from ..state import Attempt, EscalationNote
from ..tools import DocgenTools


@dataclass
class HumanReply:
    action: Literal["reformulate", "skip"]
    text: str


class HumanChannel(Protocol):
    """Anything that can answer an escalation -- the comparison's simulated
    human, or (later) a real UI. The LangGraph variants reach a human
    through interrupt() instead; this is the Pydantic-only path."""

    def ask(self, question_id: str, question: str, note: EscalationNote) -> HumanReply: ...


@dataclass
class AnswerDeps:
    tools: DocgenTools
    sources: list[SourceSpec]
    """Only the sources THIS question may search (its sources_required)."""
    question_id: str
    question: str
    brief: str = ""
    """The user's own description of the job -- the only domain context."""
    enhancements: Enhancements = NONE
    related_context: str = ""
    """Earlier answers the caller judged relevant -- empty for an unrelated
    question, so each question starts from a clean context."""
    human_guidance: str | None = None
    attempts: list[Attempt] = field(default_factory=list)
    """Rejected earlier attempts (hybrid variant: the graph's retry loop)."""
    human: HumanChannel | None = None
    """Set only in the pure-Pydantic variant: makes ask_human available and
    turns on self-validation (see answerer.py's output validator)."""
    evidence: list[RetrievedChunk] = field(default_factory=list)
    """Every chunk this run's searches returned, deduplicated -- what the
    answer is validated against."""
    queries: list[str] = field(default_factory=list)
    validation_failures: int = 0
    human_asks: int = 0
    last_rejection: str = ""
    failures_after_hint: int = 0
    kept_unverified: bool = False
    """answer_after_hint kept a draft the checker still doubted."""
