"""One summary of a set of runs -- the same numbers for every tuning step, so
the evolution graphs compare like with like.

Inputs are the three things a run leaves behind: run records (variants.py),
per-question scores (scoring.py) and per-answer error labels (analysis.py).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import litellm

from ...config import get_settings


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    try:
        p, c = litellm.cost_per_token(
            model=get_settings().llm_model.removeprefix("openai/"),
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
        )
        return float(p + c)
    except Exception:
        return 0.0


def summarize(
    records: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    items: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n = len(scores) or 1
    key = lambda s: f"{s['variant']}|{s['repeat']}|{s['question_id']}"  # noqa: E731
    by_cat: dict[str, list[float]] = defaultdict(list)
    per_q: dict[str, list[float]] = defaultdict(list)
    for s in scores:
        by_cat[s["category"]].append(s["correctness"] or 0.0)
        per_q[s["question_id"]].append(s["correctness"] or 0.0)
    lab = [labels.get(key(s), {}) for s in scores]
    decisions = [x for x in lab if x.get("decision_question")]
    needs = [s for s in scores if s["category"] == "needs_human"]
    unneeded = [s for s in scores if s["escalation_expectation"] == "unnecessary"]
    escalated = [s for s in scores if s["escalated"] and s["category"] != "no_answer"]
    questions = sum(len(r["outcomes"]) for r in records) or 1
    tin = sum(r["input_tokens"] for r in records)
    tout = sum(r["output_tokens"] for r in records)
    tools: dict[str, int] = defaultdict(int)
    for r in records:
        for e in r["tool_events"]:
            tools[e["tool"]] += 1
    return {
        "answers": len(scores),
        "correctness": _mean([s["correctness"] or 0.0 for s in scores]),
        "key_fact_recall": _mean(
            [s["key_fact_recall"] for s in scores if s["key_fact_recall"] is not None]
        ),
        "confidently_wrong": sum(bool(x.get("confidently_wrong")) for x in lab) / n,
        "decision_right": (
            sum(x.get("decision_correct") is True for x in decisions) / max(1, len(decisions))
        ),
        "decision_wrong": (
            sum(x.get("decision_correct") is False for x in decisions) / max(1, len(decisions))
        ),
        "needs_human_asked": _mean([1.0 if s["escalated"] else 0.0 for s in needs]),
        "unnecessary_escalation": _mean([1.0 if s["escalated"] else 0.0 for s in unneeded]),
        "right_after_hint": _mean(
            [1.0 if (s["correctness"] or 0) >= 0.7 else 0.0 for s in escalated]
        ),
        "error_types": {
            t: sum(1 for x in lab if x.get("error_type") == t)
            for t in sorted({x.get("error_type", "?") for x in lab})
        },
        "by_category": {c: _mean(v) for c, v in sorted(by_cat.items())},
        "seconds_per_question": sum(r["seconds"] for r in records) / questions,
        "requests_per_question": sum(r["requests"] for r in records) / questions,
        "tokens_per_question": [tin / questions, tout / questions],
        "cost_per_1000": 1000 * cost_usd(tin, tout) / questions,
        "tools_per_question": {t: c / questions for t, c in sorted(tools.items())},
        "crashed_runs": sum(1 for r in records if r["error"]),
        "per_question": {q: _mean(v) for q, v in sorted(per_q.items())},
    }
