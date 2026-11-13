"""clarify_first: ask the human BEFORE searching when the question depends on a
fact about them that no document can hold.

Without this, the graph only reaches a human after three rejected answers --
and the comparison showed that an answer built on an assumption ("acceptable
for our engines" without knowing which engines) is rarely rejected, so the
questions that most need a person almost never got one (17% for the graph).

Fail-soft in the safe direction: an unparsable reply means "no need to ask",
so a formatting slip costs at most the old behaviour, never a stuck run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ...providers.base import LLMProvider
from ...tracing import get_rendered_prompt, traced_span, update_span_output
from ..guidance import CLARIFY_PROMPT, brief_section
from ..state import EscalationNote

_JSON = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class ClarifyDecision:
    needs_requester_info: bool
    missing_fact: str = ""
    question_for_human: str = ""


def clarify_question(question: str, brief: str, llm: LLMProvider) -> tuple[ClarifyDecision, bool]:
    """Returns (decision, whether a model response actually came back)."""
    prompt = get_rendered_prompt(
        "docgen_clarify_prompt", CLARIFY_PROMPT, brief=brief_section(brief), question=question
    )
    try:
        with traced_span("docgen_clarify", as_type="generation", input=prompt) as span:
            raw = llm.generate([{"role": "user", "content": prompt}])
            update_span_output(span, raw)
    except Exception:
        return ClarifyDecision(False), False
    match = _JSON.search(raw)
    try:
        parsed = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        parsed = {}
    if not isinstance(parsed, dict) or parsed.get("needs_requester_info") is not True:
        return ClarifyDecision(False), True
    return ClarifyDecision(
        True, str(parsed.get("missing_fact", "")), str(parsed.get("question_for_human", ""))
    ), True


def note_for(decision: ClarifyDecision, question: str) -> EscalationNote:
    return {
        "what_i_searched": "Nothing yet: I first checked whether the documents alone can answer "
        "this question.",
        "what_i_found": "Not searched yet -- the answer would change with a fact only you know.",
        "why_not_enough": decision.missing_fact or "The answer depends on your own situation.",
        "question_for_human": decision.question_for_human
        or f"Before I search, can you tell me which case this is about: {question}",
    }
