"""Turns raw run records + scores into the comparison tables, plus the wiring
checks that decide whether those tables can be trusted at all."""

from __future__ import annotations

import io
import statistics
import tokenize
from collections import defaultdict
from pathlib import Path
from typing import Any

import litellm

from ...config import get_settings
from .scoring import ScoredQuestion
from .variants import VARIANTS

_SRC = Path(__file__).resolve().parents[2]
NAMES = {"langgraph": "A · LangGraph", "pydantic": "B · Pydantic AI", "hybrid": "C · Hybrid"}

# What each variant's OWN code is (shared plumbing -- corpus.py, tools.py,
# retrieval, ingestion -- is identical for all three and excluded).
_CODE = {
    "langgraph": [
        "docgen/graph.py",
        "docgen/nodes/answering.py",
        "docgen/nodes/escalation.py",
        "docgen/nodes/harmonize.py",
        "docgen/validation.py",
    ],
    "pydantic": [
        "docgen/pydantic_agent.py",
        "docgen/agents/__init__.py",
        "docgen/agents/answerer.py",
        "docgen/agents/validator.py",
        "docgen/agents/writers.py",
        "docgen/agents/models.py",
        "docgen/agents/deps.py",
    ],
    "hybrid": [
        "docgen/hybrid_graph.py",
        "docgen/agents/__init__.py",
        "docgen/agents/answerer.py",
        "docgen/agents/validator.py",
        "docgen/agents/writers.py",
        "docgen/agents/models.py",
        "docgen/agents/deps.py",
    ],
}
_MOVING_PARTS = {
    "langgraph": "11 graph nodes, 6 hand-written prompts parsed as text/JSON, fixed retry "
    "budget, interrupt() + SQLite checkpointer",
    "pydantic": "1 orchestrator + 4 agents, 4 tools, 5 typed outputs, 2 output validators; "
    "no checkpointing (a pause can't survive a restart)",
    "hybrid": "9 graph nodes, 4 agents, 3 tools, typed outputs; interrupt() + SQLite "
    "checkpointer kept",
}


def code_lines(rel_paths: list[str]) -> int:
    """Lines of code excluding blank lines, comments and docstrings."""
    total = 0
    for rel in rel_paths:
        source = (_SRC / rel).read_text()
        lines: set[int] = set()
        prev = None
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.STRING and prev in (
                None,
                tokenize.INDENT,
                tokenize.NEWLINE,
                tokenize.DEDENT,
            ):
                pass  # a bare string statement = docstring
            elif tok.type not in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENDMARKER,
            ):
                lines.update(range(tok.start[0], tok.end[0] + 1))
            if tok.type not in (tokenize.COMMENT, tokenize.NL):
                prev = tok.type
        total += len(lines)
    return total


def _mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def _pct_sd(per_repeat: list[float | None]) -> str:
    clean = [v for v in per_repeat if v is not None]
    if not clean:
        return "n/a"
    mean = sum(clean) / len(clean)
    if len(clean) < 2:
        return f"{100 * mean:.0f}%"
    return f"{100 * mean:.0f}% ± {100 * statistics.stdev(clean):.0f}"


def _cost(input_tokens: int, output_tokens: int) -> float | None:
    try:
        prompt, completion = litellm.cost_per_token(
            model=get_settings().llm_model.removeprefix("openai/"),
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
        )
        return float(prompt + completion)
    except Exception:
        return None


def wiring_checks(records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    for variant in VARIANTS:
        runs = [r for r in records if r["variant"] == variant]
        if not runs:
            continue
        events = [e for r in runs for e in r["tool_events"]]
        searches = [e for e in events if e["tool"] == "search"]
        inspects = [e for e in events if e["tool"] == "inspect_corpus"]
        scoped = [e for e in searches if e["args"]["doc_ids_applied"]]
        name = NAMES[variant]
        if not searches:
            errors.append(f"{name}: search was never called -- the tool is not wired.")
        if not inspects:
            (errors if variant == "langgraph" else notes).append(
                f"{name}: inspect_corpus was never called"
                + (
                    " -- the graph step is not wired."
                    if variant == "langgraph"
                    else " (the model never chose to)."
                )
            )
        for e in scoped:
            if not set(e["result"]["result_doc_ids"]) <= set(e["args"]["doc_ids_applied"]):
                errors.append(
                    f"{name}: a doc_ids-scoped search returned other documents "
                    f"({e['args']['query']!r})."
                )
        notes.append(
            f"{name}: {len(searches)} searches ({len(scoped)} narrowed by doc_ids), "
            f"{len(inspects)} inspect_corpus calls, "
            f"{sum(len(r['escalations']) for r in runs)} human escalations."
        )
        # Wall-clock latency is only meaningful if the machine was awake and the
        # network sane: seconds-per-request far above the variant's median
        # means the run waited on something other than its own work (a laptop
        # sleep, a stalled connection). Such a run must be re-run, not averaged.
        per_req = sorted(r["seconds"] / max(1, r["requests"]) for r in runs)
        median = per_req[len(per_req) // 2]
        for r in runs:
            if r["seconds"] / max(1, r["requests"]) > 3 * median:
                errors.append(
                    f"{name}: run {r['field']}/{r['dossier']} r{r['repeat']} took "
                    f"{r['seconds']:.0f} s ({r['seconds'] / max(1, r['requests']):.1f} "
                    f"s/request vs a median of {median:.1f}) -- latency contaminated, "
                    "delete its raw file and re-run."
                )
        for r in runs:
            for qid, ok in r["hint_reached_model"].items():
                if not ok:
                    errors.append(
                        f"{name}: the human's hint for {qid} never reached a later "
                        "model request -- the redirect is not wired."
                    )
            if r["error"]:
                errors.append(
                    f"{name}: run {r['field']}/{r['dossier']} r{r['repeat']} crashed: "
                    f"{r['error'].strip().splitlines()[-1][:200]}"
                )
    return errors, notes


def build_report(
    records: list[dict[str, Any]], scored: list[ScoredQuestion], judge_model: str
) -> str:
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in records)]
    by_v: dict[str, list[ScoredQuestion]] = defaultdict(list)
    for s in scored:
        by_v[s.variant].append(s)
    repeats = sorted({r["repeat"] for r in records})

    def per_repeat(variant: str, pick: Any) -> list[float | None]:
        return [_mean([pick(s) for s in by_v[variant] if s.repeat == rep]) for rep in repeats]

    def subset(variant: str, **filters: Any) -> list[ScoredQuestion]:
        return [s for s in by_v[variant] if all(getattr(s, k) == v for k, v in filters.items())]

    rows: list[tuple[str, list[str]]] = []

    def row(label: str, fn: Any) -> None:
        rows.append((label, [fn(v) for v in variants]))

    def runs_of(v: str) -> list[dict[str, Any]]:
        return [r for r in records if r["variant"] == v]

    def n_questions(v: str) -> int:
        return sum(len(r["outcomes"]) for r in runs_of(v)) or 1

    # ---- precision
    row(
        "**Answer correctness** (LLM judge vs expert, mean ± sd over repeats)",
        lambda v: _pct_sd(per_repeat(v, lambda s: s.correctness)),
    )
    row(
        "Key-fact recall (exact values found in the answer, no LLM)",
        lambda v: _pct(_mean([s.key_fact_recall for s in by_v[v]])),
    )
    row(
        "No-answer questions handled honestly",
        lambda v: _pct(_mean([s.correctness for s in subset(v, category="no_answer")])),
    )
    row(
        "Hallucination on no-answer questions",
        lambda v: _pct(
            _mean(
                [
                    1.0 if s.answered and (s.correctness or 0) < 0.5 else 0.0
                    for s in subset(v, category="no_answer")
                ]
            )
        ),
    )
    row(
        "False refusals (answerable but no answer produced)",
        lambda v: _pct(
            _mean([0.0 if s.answered else 1.0 for s in by_v[v] if s.category != "no_answer"])
        ),
    )
    # ---- human in the loop
    row(
        "**Asked the human when needed** (needs-human questions escalated)",
        lambda v: _pct(
            _mean([1.0 if s.escalated else 0.0 for s in subset(v, category="needs_human")])
        ),
    )
    row(
        "Unnecessary escalations (clear/complex questions escalated)",
        lambda v: _pct(
            _mean(
                [
                    1.0 if s.escalated else 0.0
                    for s in by_v[v]
                    if s.escalation_expectation == "unnecessary"
                ]
            )
        ),
    )
    row(
        "Escalation message quality (searched / found / why / ask)",
        lambda v: _pct(_mean([s.note_quality for s in by_v[v]])),
    )
    row(
        "Correct after the human's redirect (escalated questions, judge ≥ 0.7)",
        lambda v: _pct(
            _mean([1.0 if (s.correctness or 0) >= 0.7 else 0.0 for s in by_v[v] if s.escalated])
        ),
    )
    row(
        "Needs-human questions correct in the end",
        lambda v: _pct(_mean([s.correctness for s in subset(v, category="needs_human")])),
    )
    # ---- latency / cost
    row(
        "**Latency** — seconds per question (mean over runs)",
        lambda v: f"{_mean([r['seconds'] / max(1, len(r['outcomes'])) for r in runs_of(v)]):.1f} s",
    )
    row(
        "Latency — slowest run, seconds per question",
        lambda v: f"{max(r['seconds'] / max(1, len(r['outcomes'])) for r in runs_of(v)):.1f} s",
    )
    row(
        "LLM requests per question",
        lambda v: f"{sum(r['requests'] for r in runs_of(v)) / n_questions(v):.1f}",
    )
    row(
        "Tokens per question (input / output)",
        lambda v: (
            f"{sum(r['input_tokens'] for r in runs_of(v)) / n_questions(v):,.0f} / "
            f"{sum(r['output_tokens'] for r in runs_of(v)) / n_questions(v):,.0f}"
        ),
    )

    def cost_per_q(v: str) -> str:
        c = _cost(
            sum(r["input_tokens"] for r in runs_of(v)), sum(r["output_tokens"] for r in runs_of(v))
        )
        return "n/a" if c is None else f"${1000 * c / n_questions(v):.2f} per 1,000 q"

    row("**Cost** (list price, judge excluded)", cost_per_q)

    def tool_rate(v: str, tool: str) -> float:
        calls = sum(1 for r in runs_of(v) for e in r["tool_events"] if e["tool"] == tool)
        return calls / n_questions(v)

    row(
        "Tool calls per question (search / inspect_corpus)",
        lambda v: f"{tool_rate(v, 'search'):.1f} / {tool_rate(v, 'inspect_corpus'):.2f}",
    )
    # ---- complexity
    row(
        "**Complexity** — own lines of code (no blanks/comments/docstrings)",
        lambda v: str(code_lines(_CODE[v])),
    )
    row("Complexity — moving parts", lambda v: _MOVING_PARTS[v])
    # ---- health
    row(
        "Runs / crashed runs / unscored answers",
        lambda v: (
            f"{len(runs_of(v))} / {sum(1 for r in runs_of(v) if r['error'])} / "
            f"{sum(1 for s in by_v[v] if s.correctness is None)}"
        ),
    )

    out = io.StringIO()
    header = "| Metric | " + " | ".join(NAMES[v] for v in variants) + " |"
    out.write(header + "\n|" + "---|" * (len(variants) + 1) + "\n")
    for label, cells in rows:
        out.write(f"| {label} | " + " | ".join(cells) + " |\n")

    def breakdown(title: str, attr: str, values: list[str]) -> None:
        out.write(
            f"\n### Correctness by {title}\n\n| {title} | n | "
            + " | ".join(NAMES[v] for v in variants)
            + " |\n|"
            + "---|" * (len(variants) + 2)
            + "\n"
        )
        for value in values:
            n = len([s for s in scored if getattr(s, attr) == value and s.variant == variants[0]])
            cells = [
                _pct(_mean([s.correctness for s in by_v[v] if getattr(s, attr) == value]))
                for v in variants
            ]
            out.write(f"| {value} | {n} | " + " | ".join(cells) + " |\n")

    breakdown("category", "category", ["clear", "ambiguous", "no_answer", "complex", "needs_human"])
    breakdown(
        "where the answer is hidden",
        "hidden_in",
        ["pdf_table", "pdf_prose", "docx", "pptx", "image", "xlsx", "multi"],
    )
    breakdown("field", "field", ["fuel", "oil"])
    out.write(
        f"\nJudge model: `{judge_model}`; agents' model: `{get_settings().llm_model}`. "
        f"Repeats: {len(repeats)}. Questions per variant per repeat: "
        f"{len(scored) // max(1, len(variants) * len(repeats))}.\n"
    )
    return out.getvalue()
