"""ask_human: the real human-in-the-loop escalation, replacing
nodes/answering.py's escalate() as the subgraph's terminal step on the
"escalate" branch -- escalate() still runs first (it marks the
question's status, visible in state WHILE this node is paused, since
interrupt() halts before this node returns anything of its own).

A human gets three choices (HumanResponse.action), not just "supply
the answer": answer it directly, skip it entirely, or reformulate --
give steering guidance without writing the answer themselves or
touching the original question's own wording. interrupt()'s
response_schema is what makes this a validated, structured choice
rather than a bare string the caller has to parse by hand -- a
malformed resume value raises pydantic.ValidationError and leaves the
graph exactly where it was, so the human (or the CLI) can just retry
with a valid one.

LangGraph re-runs a node that calls interrupt() from its own top on
resume -- everything here before the interrupt() call must therefore
be side-effect-free (it IS: just reading state and building a plain
dict to surface), and the actual branching only happens AFTER
interrupt() returns, which is only true once a human has actually
responded.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict

from langgraph.types import interrupt

from ...providers.base import LLMProvider
from ...tracing import get_rendered_prompt, labelled_model_call
from ..guidance import FOCUSED_ASK
from ..state import DocGenState, EscalationNote, InProgress
from .answering import question_by_id, record_answer
from .retrieval import chunk_label

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_NOTE_PROMPT_NAME = "docgen_escalation_note_prompt"

_NOTE_PROMPT = """## ROLE
You write a short message to a human expert, because an automated assistant could not answer a \
QUESTION from the documents after several attempts. The expert has not seen any of the work so far.

## TASK
Using the ATTEMPTS (each search query, the draft answer, and why it was rejected) and the \
EVIDENCE retrieved, explain in plain language:
- what_i_searched: which searches/documents were tried;
- what_i_found: the most relevant things actually found (quote values and document names);
- why_not_enough: why that does not answer the question (missing value, ambiguity, a fact only \
the requester knows, conflicting sources, ...);
- question_for_human: ONE specific question whose answer would unblock it.{{ask_rule}}

## OUTPUT FORMAT
Respond with EXACTLY one JSON object, nothing else:
{"what_i_searched": "...", "what_i_found": "...", "why_not_enough": "...", \
"question_for_human": "..."}

## QUESTION
{{question}}

## ATTEMPTS
{{attempts}}

## EVIDENCE
{{evidence}}"""


def fallback_note(question: str, current: InProgress) -> EscalationNote:
    """Deterministic note used when the LLM-written one fails -- still the
    four parts, assembled from the attempt history, so a human always gets
    a message rather than a raw dump."""
    attempts = current["attempts"]
    return {
        "what_i_searched": "; ".join(a["query"] for a in attempts if a["query"]) or "nothing yet",
        "what_i_found": ", ".join(sorted({chunk_label(c) for c in current["chunks"]}))
        or "no relevant passages",
        "why_not_enough": attempts[-1]["reason"] if attempts else "no answer could be validated",
        "question_for_human": f"Can you point me to where this is answered: {question}",
    }


def write_escalation_note(
    question: str, current: InProgress, llm: LLMProvider, focused: bool = False
) -> tuple[EscalationNote, bool]:
    """Returns (note, whether a response actually came back) -- the second
    value is for docgen/graph.py's usage counter, which only counts calls
    that returned, the same rule every other LLM node follows."""
    attempts = (
        "\n".join(
            f"- query {a['query']!r} -> answer {a['answer']!r} -> rejected: {a['reason']}"
            for a in current["attempts"]
        )
        or "- (none)"
    )
    chunks = current["chunks"] or [c for a in current["attempts"] for c in a["chunks"]]
    evidence = "\n\n".join(f"[{chunk_label(c)}] {c.chunk.text[:700]}" for c in chunks[:8])
    prompt = get_rendered_prompt(
        _NOTE_PROMPT_NAME,
        _NOTE_PROMPT,
        question=question,
        attempts=attempts,
        evidence=evidence or "(none)",
        ask_rule=(" " + FOCUSED_ASK) if focused else "",
    )
    try:
        with labelled_model_call("write note for the human"):
            raw = llm.generate([{"role": "user", "content": prompt}])
    except Exception:
        return fallback_note(question, current), False
    try:
        match = _JSON_OBJECT_RE.search(raw)
        parsed = json.loads(match.group(0)) if match else None
        keys = ("what_i_searched", "what_i_found", "why_not_enough", "question_for_human")
        if isinstance(parsed, dict) and all(isinstance(parsed.get(k), str) for k in keys):
            return {k: parsed[k] for k in keys}, True  # type: ignore[return-value]
    except json.JSONDecodeError:
        pass
    return fallback_note(question, current), True


class HumanResponse(TypedDict):
    action: Literal["answer", "reformulate", "skip"]
    text: str
    """The final answer (action="answer"), steering guidance for the
    next automated attempt (action="reformulate"), or unused
    (action="skip")."""


def ask_human(state: DocGenState) -> dict[str, Any]:
    current = state["current"]
    assert current is not None
    question = question_by_id(state["questions"], current["question_id"])
    payload: dict[str, Any] = {
        "kind": "ask_human",
        "question_id": question["id"],
        "question": question["text"],
        "message": current.get("escalation") or fallback_note(question["text"], current),
        "chunks": current["chunks"],
        "attempts": current["attempts"],
    }
    if current["human_guidance"]:
        # A re-escalation after a reformulate that still didn't work --
        # show the human what they already told it, so they're not
        # repeating themselves blind.
        payload["previous_guidance"] = current["human_guidance"]

    response = interrupt(payload, response_schema=HumanResponse)

    if response["action"] == "answer":
        return record_answer(state, current, response["text"], "human")

    if response["action"] == "skip":
        questions = [
            {**q, "status": "skipped"} if q["id"] == current["question_id"] else q
            for q in state["questions"]
        ]
        return {"questions": questions, "current": None}

    # "reformulate" -- a fresh attempt budget, steered by the human's
    # guidance, for the SAME question (Question.text is never rewritten).
    return {
        "current": {
            "question_id": current["question_id"],
            "query": "",
            "chunks": [],
            "answer": "",
            "attempts": [],
            "valid": None,
            "human_guidance": response["text"],
        }
    }
