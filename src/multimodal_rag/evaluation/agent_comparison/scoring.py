"""Scores RunRecords -- always OUTSIDE the usage window, so judge calls never
count toward a variant's cost.

Per question:
- correctness (0-1): the project's existing correctness judge prompt
  (evaluation/judge.py), comparing the final answer with the expert answer.
  A question with no answer at all scores 1.0 if it was a "no answer"
  question (nothing was fabricated) and 0.0 otherwise -- the same rule
  run_docgen_eval.py already applies.
- key-fact recall (0-1): exact values found in the answer by code, no LLM.
- escalation: was the human asked, and how good was the message (4 yes/no
  criteria, judged by an LLM)?

The judge model is separate from the agents' model (default gpt-4o vs the
agents' gpt-4o-mini) so a variant isn't graded by the same model that wrote
its answer, and the grading is steadier than a small model's.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ...config import get_settings
from ...providers.base import LLMProvider
from ...providers.factory import llm_from_override
from ..judge import _CORRECTNESS_PROMPT, JudgeParseError, _extract_score
from .facts import fact_recall

_NOTE_PROMPT = """## ROLE
You are a strict grader of messages that an AI assistant sends to a human expert when it cannot \
answer a question alone. The expert has NOT seen the assistant's work.

## TASK
For the MESSAGE below, answer each criterion with 1 (clearly met) or 0 (not met):
- searched: it says concretely what was searched or which documents were checked;
- found: it says concretely what was found (values, document names), or clearly that nothing \
relevant was found;
- why: it explains specifically why that is not enough to answer;
- ask: it ends with ONE specific, answerable question for the human (not a vague "please help").

## OUTPUT FORMAT
Exactly one JSON object, nothing else: {{"searched": 0 or 1, "found": 0 or 1, "why": 0 or 1, \
"ask": 0 or 1}}

## ORIGINAL QUESTION
{question}

## MESSAGE
{message}"""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def judge_llm(model: str) -> LLMProvider:
    s = get_settings()
    # Temperature 0: a judge that scores the same answer differently run to run
    # adds noise to exactly the small differences the tuning has to see.
    return llm_from_override(
        "litellm",
        model,
        s.llm_base_url,
        s.llm_api_key,
        allow_external=s.allow_external,
        temperature=0.0,
    )


def correctness(llm: LLMProvider, question: str, answer: str, expert: str) -> float | None:
    prompt = _CORRECTNESS_PROMPT.format(question=question, reference_answer=expert, answer=answer)
    for _ in range(2):
        try:
            return _extract_score(llm.generate([{"role": "user", "content": prompt}]))
        except JudgeParseError:
            continue
    return None


def note_quality(llm: LLMProvider, question: str, note: dict[str, str]) -> float | None:
    message = "\n".join(f"{k}: {v}" for k, v in note.items())
    for _ in range(2):
        raw = llm.generate(
            [{"role": "user", "content": _NOTE_PROMPT.format(question=question, message=message)}]
        )
        match = _JSON.search(raw)
        try:
            parsed = json.loads(match.group(0)) if match else None
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            values = [parsed.get(k) for k in ("searched", "found", "why", "ask")]
            if all(v in (0, 1) for v in values):
                return sum(values) / 4  # type: ignore[arg-type]
    return None


@dataclass
class ScoredQuestion:
    variant: str
    repeat: int
    question_id: str
    field: str
    category: str
    hidden_in: str
    escalation_expectation: str
    answered: bool
    correctness: float | None
    key_fact_recall: float | None
    escalated: bool
    note_quality: float | None
    hint_reached_model: bool | None
    error: bool


def score_run(
    record: dict[str, Any], items: dict[str, dict[str, Any]], llm: LLMProvider
) -> list[ScoredQuestion]:
    escalations: dict[str, list[dict[str, Any]]] = {}
    for esc in record["escalations"]:
        escalations.setdefault(esc["question_id"], []).append(esc)
    outcomes = {o["question_id"]: o for o in record["outcomes"]}
    scored = []
    for qid, item in items.items():
        if item["dossier"] != record["dossier"] or item["field"] != record["field"]:
            continue
        outcome = outcomes.get(qid)
        answer = outcome["answer"] if outcome else None
        if answer is None:
            score: float | None = 1.0 if item["expect_refusal"] else 0.0
        else:
            score = correctness(llm, item["question"], answer, item["expert_answer"])
        q_escs = escalations.get(qid, [])
        quality = note_quality(llm, item["question"], q_escs[0]["note"]) if q_escs else None
        scored.append(
            ScoredQuestion(
                variant=record["variant"],
                repeat=record["repeat"],
                question_id=qid,
                field=item["field"],
                category=item["category"],
                hidden_in=item["hidden_in"],
                escalation_expectation=item["escalation"],
                answered=answer is not None,
                correctness=score,
                key_fact_recall=fact_recall(answer, item["key_facts"]),
                escalated=bool(q_escs),
                note_quality=quality,
                hint_reached_model=record["hint_reached_model"].get(qid),
                error=record["error"] is not None,
            )
        )
    return scored
