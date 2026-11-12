"""Second-pass analysis of a finished comparison run: WHY answers were wrong.

Two investigations, both written to <run>/analysis/:

1. Evidence replay (no LLM). Every search a variant made is in its run record
   (query, source, the doc_ids it applied). Retrieval is deterministic for a
   fixed index, so each search is re-run and its returned chunks are checked
   for the question's key facts. Per question-run this says whether the
   evidence ever reached the model -- separating "never found it" (a search
   problem) from "found it and still answered wrong" (a reasoning problem).

2. Error classification (gpt-4o). Every answer is labelled with one error
   type, whether it was confidently wrong (a wrong value or a wrong
   pass/fail stated as fact) and, for questions asking for a decision,
   whether the decision itself was right. This is what "how wrong can it
   be" means for someone about to rely on it.

Run: `uv run python -m multimodal_rag.evaluation.agent_comparison.analysis <run dir>`
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ...retrieval.schema import RetrievalMethod
from ...stores.filters import SearchFilter
from .corpus_setup import DATA_ROOT, build_comparison_stack, tag_for
from .facts import contains_fact
from .scoring import judge_llm

_CLASSIFY_PROMPT = """## ROLE
You audit answers produced by an AI assistant about aviation fuel / turbine oil qualification \
documents. You compare the ASSISTANT ANSWER with the EXPERT ANSWER (the ground truth).

## LABELS
error_type -- exactly one:
- "none": the answer agrees with the expert answer in substance.
- "missed_evidence": it says the information is not in the documents / not reported, but the \
expert answer shows it is.
- "wrong_value": it states a value (number, ID, date, status) that differs from the expert answer.
- "wrong_reasoning": values are right, but the rule, limit, comparison or conclusion is wrong \
(wrong limit applied, wrong unit conversion, wrong pass/fail logic, wrong revision).
- "assumed_context": it silently assumed a fact only the requester knows (engine variant, \
station, concession, which test) instead of asking, and that assumption made it wrong.
- "chose_one_reading": an ambiguous question; it answered only one reading, not the intended one, \
without mentioning the others.
- "incomplete": right as far as it goes, but leaves out a meaningful part of the expert answer.
- "hallucinated": the expert says the information does not exist, but the answer invents it.
- "no_answer": the assistant produced no answer at all.

confidently_wrong -- true only if the answer states something WRONG as fact (a wrong value, or a \
wrong yes/no / pass/fail), without hedging. Saying "not found" or being incomplete is NOT \
confidently wrong.

decision_question -- true if the question asks for a yes/no, pass/fail, acceptable/not decision.
decision_correct -- for a decision question: true/false whether the assistant's decision matches \
the expert's; null if it gave no decision or it is not a decision question.

## OUTPUT
Exactly one JSON object: {"error_type": "...", "confidently_wrong": true|false, \
"decision_question": true|false, "decision_correct": true|false|null, "why": "<one short sentence>"}

## QUESTION ({category})
{question}

## EXPERT ANSWER
{expert}

## WHAT THE HUMAN SAID WHEN ASKED (only shown to the assistant if it asked)
{hint}

## ASSISTANT ANSWER
{answer}"""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def _load(run_dir: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], dict[str, Any]]]:
    raw = run_dir / "raw"
    records = [
        json.loads(p.read_text())
        for p in sorted(raw.glob("*__r*.json"))
        if not p.name.startswith("score__")
    ]
    scores: dict[tuple[str, int, str], dict[str, Any]] = {}
    for p in raw.glob("score__*.json"):
        for s in json.loads(p.read_text()):
            scores[(s["variant"], s["repeat"], s["question_id"])] = s
    return records, scores


def evidence_replay(
    records: list[dict[str, Any]], items: dict[str, dict[str, Any]]
) -> dict[str, float | None]:
    """(variant|repeat|qid) -> fraction of the question's key facts present in
    at least one chunk the variant's searches returned (None: no key facts)."""
    stack = build_comparison_stack()
    cache: dict[tuple[str, str, tuple[str, ...]], list[str]] = {}
    out: dict[str, float | None] = {}
    for record in records:
        tag_of = {
            "task_docs": tag_for(record["field"], record["dossier"]),
            "reference_kb": tag_for(record["field"], "reference"),
        }
        texts: dict[str, list[str]] = defaultdict(list)
        for event in record["tool_events"]:
            if event["tool"] != "search" or not event["question_id"]:
                continue
            args = event["args"]
            key = (args["query"], tag_of[args["source"]], tuple(args["doc_ids_applied"]))
            if key not in cache:
                results = stack.retriever.retrieve(
                    args["query"],
                    method=RetrievalMethod.HYBRID_RRF,
                    top_k=5,
                    doc_ids=list(args["doc_ids_applied"]) or None,
                    search_filter=SearchFilter(any_of={"tags": [key[1]]}),
                )
                cache[key] = [r.text for r in results]
            texts[event["question_id"]].extend(cache[key])
        for qid, item in items.items():
            if (item["field"], item["dossier"]) != (record["field"], record["dossier"]):
                continue
            facts = item["key_facts"]
            k = f"{record['variant']}|{record['repeat']}|{qid}"
            if not facts:
                out[k] = None
                continue
            derived = item.get("derived_from", {})
            found = sum(any(contains_fact(t, derived.get(f, f)) for t in texts[qid]) for f in facts)
            out[k] = found / len(facts)
    print(f"  replayed {len(cache)} distinct searches", flush=True)
    return out


def classify_all(
    records: list[dict[str, Any]], items: dict[str, dict[str, Any]], judge_model: str
) -> dict[str, dict[str, Any]]:
    llm = judge_llm(judge_model)
    jobs = []
    for record in records:
        asked = {e["question_id"] for e in record["escalations"]}
        for o in record["outcomes"]:
            item = items[o["question_id"]]
            jobs.append(
                (
                    f"{record['variant']}|{record['repeat']}|{o['question_id']}",
                    item,
                    o["answer"],
                    o["question_id"] in asked,
                )
            )

    def run(job: tuple[str, dict[str, Any], str | None, bool]) -> tuple[str, dict[str, Any]]:
        key, item, answer, asked = job
        if answer is None:
            return key, {
                "error_type": "no_answer",
                "confidently_wrong": False,
                "decision_question": None,
                "decision_correct": None,
                "why": "",
            }
        prompt = (
            _CLASSIFY_PROMPT.replace("{category}", item["category"])
            .replace("{question}", item["question"])
            .replace("{expert}", item["expert_answer"])
            .replace("{hint}", item["human_hint"] if asked else "(the assistant did not ask)")
            .replace("{answer}", answer)
        )
        for _ in range(3):
            match = _JSON.search(llm.generate([{"role": "user", "content": prompt}]))
            try:
                parsed = json.loads(match.group(0)) if match else None
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and "error_type" in parsed:
                return key, parsed
        return key, {
            "error_type": "unclassified",
            "confidently_wrong": False,
            "decision_question": None,
            "decision_correct": None,
            "why": "",
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(pool.map(run, jobs))
    return results


def main() -> None:
    run_dir = Path(sys.argv[1])
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    out_dir = run_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    items = {i["id"]: i for i in json.loads((DATA_ROOT / "comparison_qa.json").read_text())}
    records, _ = _load(run_dir)
    if what in ("all", "evidence"):
        (out_dir / "evidence.json").write_text(
            json.dumps(evidence_replay(records, items), indent=1)
        )
        print("evidence replay written", flush=True)
    if what in ("all", "classify"):
        (out_dir / "classification.json").write_text(
            json.dumps(classify_all(records, items, "gpt-4o"), indent=1)
        )
        print("classification written", flush=True)


if __name__ == "__main__":
    main()
