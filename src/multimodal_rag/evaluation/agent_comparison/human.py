"""The simulated human every variant escalates to.

Fixed policy, identical for all three variants:
- first time a question is escalated: reply with that question's
  `human_hint` (a "reformulate" -- steer the agent, don't answer for it);
- any later escalation of the same question: "skip".
Every escalation's message is kept, so its quality can be judged later.

The human never writes the answer itself: an answer that ends up right
after a hint was still produced by the agent from the documents, which is
what "recovery after redirect" measures.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ...docgen.agents.deps import HumanReply
from ...docgen.state import EscalationNote


@dataclass
class EscalationRecord:
    question_id: str
    note: EscalationNote
    action: str
    reply_text: str
    at: float = field(default_factory=time.time)


class SimulatedHuman:
    def __init__(self, hints: dict[str, str]) -> None:
        self._hints = hints
        self.records: list[EscalationRecord] = []

    def ask(self, question_id: str, question: str, note: EscalationNote) -> HumanReply:
        already = sum(1 for r in self.records if r.question_id == question_id)
        hint = self._hints.get(question_id)
        reply = HumanReply("reformulate", hint) if already == 0 and hint else HumanReply("skip", "")
        self.records.append(
            EscalationRecord(
                question_id,
                dict(note),  # type: ignore[arg-type]
                reply.action,
                reply.text,
            )
        )
        return reply

    def as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.records]
