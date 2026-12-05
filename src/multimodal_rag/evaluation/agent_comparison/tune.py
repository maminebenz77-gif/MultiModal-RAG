"""One tuning step: run a design with a set of enhancements on the tuning set,
score it, label its errors, and record it in the evolution log.

    uv run python -m multimodal_rag.evaluation.agent_comparison.tune \
        --design langgraph --name A2-answer-rules --enh answer_rules \
        --note "why this change, what it should fix"

    # the first-round results, re-summarised on the tuning set, as step 0:
    uv run python -m multimodal_rag.evaluation.agent_comparison.tune --seed

The log (results/evolution/log.json) is the history behind the report's
evolution graphs: every step keeps its switches, its reason, its numbers and
-- once decided -- whether it was kept. Steps are never overwritten, so a
change that did not work stays visible next to the ones that did.

Tuning only ever runs on briefs.DEV. HELD_OUT is for the final comparison.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from ...config import get_settings
from ...docgen.agents import build_agents
from ...docgen.enhancements import Enhancements
from ...docgen.state import Question
from ...tracing import (
    enable_pydantic_ai_instrumentation,
    get_langfuse_client,
    score_observation,
)
from .analysis import classify_all
from .audit import run_audit
from .briefs import BRIEFS, DEV, HELD_OUT
from .corpus_setup import DATA_ROOT, build_comparison_stack, ingest_all, sources_for
from .dataset.spec import ALL_DOSSIERS
from .metrics import summarize
from .scoring import judge_llm, score_run
from .variants import run_variant

EVOLUTION = DATA_ROOT / "results" / "evolution"
LOG = EVOLUTION / "log.json"
_JUDGE = "gpt-4o"


def _items() -> dict[str, dict[str, Any]]:
    return {i["id"]: i for i in json.loads((DATA_ROOT / "comparison_qa.json").read_text())}


def _load_log() -> list[dict[str, Any]]:
    return json.loads(LOG.read_text()) if LOG.exists() else []


def _save_entry(entry: dict[str, Any]) -> None:
    log = [e for e in _load_log() if (e["design"], e["name"]) != (entry["design"], entry["name"])]
    log.append(entry)
    EVOLUTION.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(log, indent=1))


def seed_first_round(split: str = "dev") -> None:
    """Step 0 for each design: the first full run, restricted to the tuning set."""
    run = DATA_ROOT / "results" / "full-run"
    items = _items()
    labels = json.loads((run / "analysis" / "classification.json").read_text())
    dev = set(DEV if split == "dev" else HELD_OUT)
    suffix = "" if split == "dev" else "-held-out"
    for design in ("langgraph", "pydantic", "hybrid"):
        records = [
            json.loads(p.read_text()) for p in sorted((run / "raw").glob(f"{design}__*.json"))
        ]
        records = [r for r in records if (r["field"], r["dossier"]) in dev]
        scores = []
        for p in sorted((run / "raw").glob(f"score__{design}__*.json")):
            scores += [
                s
                for s in json.loads(p.read_text())
                if (items[s["question_id"]]["field"], items[s["question_id"]]["dossier"]) in dev
            ]
        _save_entry(
            {
                "design": design,
                "name": "0-first-round" + suffix,
                "enhancements": [],
                "brief": False,
                "note": "First full run (no brief, no enhancements), tuning-set questions only, "
                "3 repeats.",
                "split": split,
                "repeats": 3,
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "summary": summarize(records, scores, labels, items),
            }
        )
        print(
            f"seeded {design}: correctness "
            f"{summarize(records, scores, labels, items)['correctness']:.2f}"
        )


def rescore_all(only: list[str] | None = None) -> None:
    """Re-judge every logged step with the current (temperature-0) judge, so
    the evolution graphs compare steps scored the same way. Answers are never
    re-generated: only the scores and error labels are recomputed. Step 0's
    answers come from the first full run, whose own files are left untouched."""
    items = _items()
    llm = judge_llm(_JUDGE)
    dev = set(DEV)
    log = _load_log()
    for entry in log:
        out = EVOLUTION / entry["design"] / entry["name"]
        if only and entry["name"] not in only:
            continue
        if entry["name"].startswith("0-first-round"):
            dev = set(DEV if entry.get("split", "dev") == "dev" else HELD_OUT)
            run = DATA_ROOT / "results" / "full-run" / "raw"
            records = [
                json.loads(p.read_text()) for p in sorted(run.glob(f"{entry['design']}__*.json"))
            ]
            records = [r for r in records if (r["field"], r["dossier"]) in dev]
        else:
            records = [
                json.loads(p.read_text())
                for p in sorted((out / "raw").glob("*__r*.json"))
                if not p.name.startswith("score__")
            ]
        out.mkdir(parents=True, exist_ok=True)
        scores: list[dict[str, Any]] = []
        for r in records:
            scores += [asdict(s) for s in score_run(r, items, llm)]
        (out / "rescored.json").write_text(json.dumps(scores, indent=1))
        labels = classify_all(records, items, _JUDGE)
        (out / "labels_rescored.json").write_text(json.dumps(labels, indent=1))
        entry["summary_rescored"] = summarize(
            records, scores, labels, items, entry.get("model") or "gpt-4o-mini"
        )
        print(
            f"{entry['design']}/{entry['name']}: {entry['summary']['correctness']:.3f} -> "
            f"{entry['summary_rescored']['correctness']:.3f}",
            flush=True,
        )
        LOG.write_text(json.dumps(log, indent=1))


def _step_llms(model: str, steps: list[str], enh: Enhancements) -> dict[str, Any]:
    """One provider per LangGraph step that should use the stronger model."""
    from ...docgen.graph import EXPLORE_TEMPERATURE
    from ...providers.factory import llm_from_override

    if not model:
        raise SystemExit("--strong-steps needs --strong-model")
    s = get_settings()

    def make(temperature: float | None) -> Any:
        return llm_from_override(
            s.llm_provider,
            model,
            s.llm_base_url,
            s.llm_api_key,
            allow_external=s.allow_external,
            temperature=temperature,
        )

    llms = {step: make(s.llm_temperature) for step in steps}
    if "plan" in steps and enh.explore_retries:
        llms["plan_retry"] = make(EXPLORE_TEMPERATURE)
    return llms


def _push_scores(
    out: Any, records: list[dict[str, Any]], scores: list[dict[str, Any]], labels: dict[str, Any]
) -> None:
    """Attaches the grader's verdict to each question's span in Langfuse, so
    wrong answers can be listed and opened there. Once per run directory."""
    marker = out / "langfuse_scored.json"
    if marker.exists():
        return
    spans = {
        (r["repeat"], qid): (r["trace_id"], obs)
        for r in records
        if r.get("trace_id")
        for qid, obs in (r.get("question_spans") or {}).items()
    }
    sent = 0
    for s in scores:
        target = spans.get((s["repeat"], s["question_id"]))
        if target is None or s.get("correctness") is None:
            continue
        label = labels.get(f"{s['variant']}|{s['repeat']}|{s['question_id']}", {})
        why = f"{label.get('error_type', '?')}: {label.get('why', '')}"
        score_observation(*target, "correctness", float(s["correctness"]), comment=why)
        score_observation(
            *target, "error type", str(label.get("error_type", "?")), data_type="CATEGORICAL"
        )
        if label.get("confidently_wrong") is not None:
            score_observation(
                *target,
                "confidently wrong",
                1.0 if label["confidently_wrong"] else 0.0,
                data_type="BOOLEAN",
            )
        sent += 1
    marker.write_text(json.dumps({"questions_scored": sent}))


def _print_comparison(entry: dict[str, Any], base: dict[str, Any] | None) -> None:
    s = entry["summary"]
    rows = [
        "correctness",
        "key_fact_recall",
        "confidently_wrong",
        "decision_right",
        "decision_wrong",
        "needs_human_asked",
        "unnecessary_escalation",
        "right_after_hint",
        "seconds_per_question",
        "cost_per_1000",
    ]
    print(f"\n== {entry['design']} / {entry['name']}  (vs {base['name'] if base else '-'})")
    for r in rows:
        now, before = s.get(r), (base["summary"].get(r) if base else None)
        delta = (
            f"{now - before:+.2f}" if isinstance(now, float) and isinstance(before, float) else ""
        )
        print(f"  {r:24s} {now if now is None else round(now, 3)!s:>8}  {delta}")
    print("  by category:", {k: round(v, 2) for k, v in s["by_category"].items()})
    print("  error types:", s["error_types"])
    print("  tools/question:", {k: round(v, 2) for k, v in s["tools_per_question"].items()})
    if base:
        flips = []
        for q, v in s["per_question"].items():
            b = base["summary"]["per_question"].get(q)
            if b is not None and v is not None and abs(v - b) >= 0.5:
                flips.append(f"{q} {b:.1f}->{v:.1f}")
        print("  big per-question changes:", flips or "none")


def main() -> None:
    # Measure the prompts in the code, never a stale copy stored in Langfuse
    # (config.Settings.prompt_source).
    os.environ["PROMPT_SOURCE"] = "code"
    get_settings.cache_clear()
    parser = argparse.ArgumentParser()
    parser.add_argument("--design", choices=["langgraph", "pydantic", "hybrid", "openai_sdk"])
    parser.add_argument("--name")
    parser.add_argument("--enh", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--split", choices=["dev", "held_out", "all"], default="dev")
    parser.add_argument("--against", default="")
    parser.add_argument("--no-brief", action="store_true")
    parser.add_argument("--seed", action="store_true")
    parser.add_argument("--decide", nargs=3, metavar=("NAME", "KEPT_OR_DROPPED", "WHY"))
    parser.add_argument("--rescore", action="store_true", help="re-judge every logged step")
    parser.add_argument("--only", default="", help="comma list of step names for --rescore")
    parser.add_argument("--strong-model", default="", help="model for --strong-steps")
    parser.add_argument(
        "--strong-steps",
        default="",
        help="LangGraph steps on --strong-model: clarify,plan,write,check,note,harmonize",
    )
    args = parser.parse_args()
    if args.seed:
        seed_first_round(args.split)
        return
    if args.rescore:
        rescore_all([x for x in args.only.split(",") if x] or None)
        return
    if args.decide:
        name, verdict, why = args.decide
        log = _load_log()
        for entry in log:
            if (entry["design"], entry["name"]) == (args.design, name):
                entry["decision"], entry["decision_why"] = verdict, why
        LOG.write_text(json.dumps(log, indent=1))
        print(f"{args.design}/{name}: {verdict}")
        return

    enh = Enhancements.of(*[x for x in args.enh.split(",") if x])
    dossiers = {"dev": DEV, "held_out": HELD_OUT, "all": DEV + HELD_OUT}[args.split]
    out = EVOLUTION / args.design / args.name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    enable_pydantic_ai_instrumentation()
    stack = build_comparison_stack()
    ingest_all(stack, log=False, only=dossiers)
    audit = run_audit(stack, only=dossiers)
    if not audit.ok:
        raise SystemExit("Audit failed: " + "; ".join(audit.errors))

    items = _items()
    agents = build_agents()
    strong_steps = [s for s in args.strong_steps.split(",") if s]
    step_llms = _step_llms(args.strong_model, strong_steps, enh) if strong_steps else None
    records = []
    for repeat in range(1, args.repeats + 1):
        for field_name, folder in dossiers:
            path = out / "raw" / f"{field_name}-{folder}__r{repeat}.json"
            if path.exists():
                records.append(json.loads(path.read_text()))
                continue
            d = next(x for x in ALL_DOSSIERS if (x.field, x.folder) == (field_name, folder))
            questions: list[Question] = [
                {
                    "id": q.id,
                    "text": q.question,
                    "sources_required": q.sources_required,  # type: ignore[typeddict-item]
                    "status": "pending",
                }
                for q in d.questions
            ]
            run = run_variant(
                args.design,
                stack=stack,
                agents=agents,
                sources=sources_for(field_name, folder),
                questions=questions,
                hints={q.id: q.human_hint for q in d.questions},
                field_name=field_name,
                dossier=folder,
                repeat=repeat,
                brief="" if args.no_brief else BRIEFS[field_name],
                enhancements=enh,
                run_label=f"{args.design}/{args.name}",
                step_llms=step_llms,
            )
            path.write_text(json.dumps(run.to_dict(), indent=1, default=str))
            records.append(run.to_dict())
            print(
                f"  r{repeat} {field_name}/{folder} {run.seconds:6.1f}s {run.requests:3d} req "
                f"{len(run.escalations)} esc {'ERROR' if run.error else 'ok'}",
                flush=True,
            )

    llm = judge_llm(_JUDGE)
    scores: list[dict[str, Any]] = []
    for r in records:
        sp = out / "raw" / f"score__{r['field']}-{r['dossier']}__r{r['repeat']}.json"
        if not sp.exists():
            sp.write_text(json.dumps([asdict(s) for s in score_run(r, items, llm)], indent=1))
        scores += json.loads(sp.read_text())
    lp = out / "labels.json"
    if not lp.exists():
        lp.write_text(json.dumps(classify_all(records, items, _JUDGE), indent=1))
    labels = json.loads(lp.read_text())
    _push_scores(out, records, scores, labels)

    entry = {
        "design": args.design,
        "name": args.name,
        "enhancements": enh.on(),
        "brief": not args.no_brief,
        "temperature": get_settings().llm_temperature,
        # Absent on round 1-2 entries, which all ran on gpt-4o-mini.
        "model": get_settings().llm_model,
        "vision_model": get_settings().vision_model,
        "strong_model": args.strong_model if strong_steps else None,
        "strong_steps": strong_steps,
        "note": args.note,
        "split": args.split,
        "repeats": args.repeats,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": summarize(records, scores, labels, items),
    }
    _save_entry(entry)
    log = [e for e in _load_log() if e["design"] == args.design and e["name"] != args.name]
    base = next((e for e in log if e["name"] == args.against), log[-1] if log else None)
    _print_comparison(entry, base)
    client = get_langfuse_client()
    if client is not None:
        client.flush()


if __name__ == "__main__":
    main()
