"""Runs the three-way comparison and writes the report.

    uv run python -m multimodal_rag.evaluation.agent_comparison.run \
        [--variants langgraph,pydantic,hybrid] [--repeats 3] \
        [--dossiers fuel/dossier-1,oil/dossier-1] [--judge-model gpt-4o] [--out DIR]

Steps: ingest (idempotent) -> answerability audit (stops on any error) ->
for each repeat, for each dossier, all variants back to back (interleaved so
a slow API hour hits every variant alike) -> score -> wiring checks ->
report.md. Each run's raw record is written to DIR/raw/ as soon as it
finishes and an existing one is reused, so an interrupted run resumes
where it stopped instead of paying again.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from ...config import get_settings
from ...docgen.agents import build_agents
from ...docgen.state import Question
from ...tracing import enable_pydantic_ai_instrumentation, get_langfuse_client
from .audit import run_audit
from .corpus_setup import DATA_ROOT, build_comparison_stack, ingest_all, sources_for
from .dataset.spec import ALL_DOSSIERS
from .report import build_report, wiring_checks
from .scoring import ScoredQuestion, judge_llm, score_run
from .variants import VARIANTS, Variant, run_variant


def _load_items() -> dict[str, dict[str, Any]]:
    items = json.loads((DATA_ROOT / "comparison_qa.json").read_text())
    return {item["id"]: item for item in items}


def main() -> None:
    # Measure the prompts in the code, never a stale copy stored in Langfuse
    # (config.Settings.prompt_source).
    os.environ["PROMPT_SOURCE"] = "code"
    get_settings.cache_clear()
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dossiers", default="")
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    variants = cast(list[Variant], args.variants.split(","))
    dossiers = [(d.field, d.folder) for d in ALL_DOSSIERS]
    if args.dossiers:
        wanted = {tuple(x.split("/")) for x in args.dossiers.split(",")}
        dossiers = [d for d in dossiers if d in wanted]
    out = (
        Path(args.out)
        if args.out
        else (DATA_ROOT / "results" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    )
    (out / "raw").mkdir(parents=True, exist_ok=True)

    print(f"Output: {out}", flush=True)
    traced = enable_pydantic_ai_instrumentation()
    print(
        "Langfuse tracing: "
        + (
            "ON (graph nodes + Pydantic AI runs, model requests and tool calls)"
            if traced
            else "off (LANGFUSE_HOST not configured)"
        ),
        flush=True,
    )
    stack = build_comparison_stack()
    print("Ingesting (idempotent)...", flush=True)
    ingest_all(stack, only=dossiers)
    audit = run_audit(stack, only=dossiers)
    print(
        f"Audit: {audit.checked_facts} key facts, {audit.checked_absences} absences checked, "
        f"{len(audit.errors)} errors, {len(audit.warnings)} warnings",
        flush=True,
    )
    for w in audit.warnings:
        print("  warning:", w)
    if not audit.ok:
        for e in audit.errors:
            print("  ERROR:", e)
        raise SystemExit("Audit failed -- fix the dataset before comparing anything.")

    items = _load_items()
    agents = build_agents()
    records: list[dict[str, Any]] = []
    for repeat in range(1, args.repeats + 1):
        for field_name, folder in dossiers:
            dossier = next(d for d in ALL_DOSSIERS if (d.field, d.folder) == (field_name, folder))
            questions: list[Question] = [
                {
                    "id": q.id,
                    "text": q.question,
                    "sources_required": q.sources_required,  # type: ignore[typeddict-item]
                    "status": "pending",
                }
                for q in dossier.questions
            ]
            hints = {q.id: q.human_hint for q in dossier.questions}
            for variant in variants:
                path = out / "raw" / f"{variant}__{field_name}-{folder}__r{repeat}.json"
                if path.exists():
                    records.append(json.loads(path.read_text()))
                    continue
                run = run_variant(
                    variant,
                    stack=stack,
                    agents=agents,
                    sources=sources_for(field_name, folder),
                    questions=questions,
                    hints=hints,
                    field_name=field_name,
                    dossier=folder,
                    repeat=repeat,
                )
                path.write_text(json.dumps(run.to_dict(), indent=1, default=str))
                records.append(run.to_dict())
                print(
                    f"  r{repeat} {field_name}/{folder} {variant:9s} {run.seconds:6.1f}s "
                    f"{run.requests:3d} req {len(run.escalations)} esc "
                    f"{'ERROR' if run.error else 'ok'}",
                    flush=True,
                )

    print("Scoring...", flush=True)
    llm = judge_llm(args.judge_model)
    scored: list[ScoredQuestion] = []
    for record in records:
        score_path = (
            out
            / "raw"
            / (
                f"score__{record['variant']}__{record['field']}-"
                f"{record['dossier']}__r{record['repeat']}.json"
            )
        )
        if score_path.exists():
            scored.extend(ScoredQuestion(**s) for s in json.loads(score_path.read_text()))
            continue
        run_scores = score_run(record, items, llm)
        score_path.write_text(json.dumps([asdict(s) for s in run_scores], indent=1))
        scored.extend(run_scores)

    errors, notes = wiring_checks(records)
    report = [
        "# Agent comparison: LangGraph vs Pydantic AI vs Hybrid\n",
        build_report(records, scored, args.judge_model),
        "\n## Wiring checks\n",
        *[f"- ERROR: {e}\n" for e in errors],
        *[f"- {n}\n" for n in notes],
        "\n## Dataset audit\n",
        f"- {audit.checked_facts} key facts found in the index, "
        f"{audit.checked_absences} 'no answer' absences confirmed.\n",
        *[f"- warning: {w}\n" for w in audit.warnings],
    ]
    (out / "report.md").write_text("".join(report))
    print("".join(report))
    client = get_langfuse_client()
    if client is not None:
        client.flush()


if __name__ == "__main__":
    main()
