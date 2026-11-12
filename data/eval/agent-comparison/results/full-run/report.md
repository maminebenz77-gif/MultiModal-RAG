# Agent comparison: LangGraph vs Pydantic AI vs Hybrid
| Metric | A · LangGraph | B · Pydantic AI | C · Hybrid |
|---|---|---|---|
| **Answer correctness** (LLM judge vs expert, mean ± sd over repeats) | 50% ± 1 | 67% ± 3 | 66% ± 4 |
| Key-fact recall (exact values found in the answer, no LLM) | 37% | 61% | 61% |
| No-answer questions handled honestly | 100% | 96% | 97% |
| Hallucination on no-answer questions | 0% | 3% | 3% |
| False refusals (answerable but no answer produced) | 7% | 7% | 5% |
| **Asked the human when needed** (needs-human questions escalated) | 17% | 40% | 23% |
| Unnecessary escalations (clear/complex questions escalated) | 16% | 13% | 7% |
| Escalation message quality (searched / found / why / ask) | 97% | 96% | 92% |
| Correct after the human's redirect (escalated questions, judge ≥ 0.7) | 17% | 39% | 15% |
| Needs-human questions correct in the end | 3% | 22% | 16% |
| **Latency** — seconds per question (mean over runs) | 14.1 s | 23.6 s | 24.4 s |
| Latency — slowest run, seconds per question | 24.7 s | 48.9 s | 49.6 s |
| LLM requests per question | 5.7 | 8.8 | 8.1 |
| Tokens per question (input / output) | 5,683 / 412 | 25,688 / 781 | 20,935 / 801 |
| **Cost** (list price, judge excluded) | $1.10 per 1,000 q | $4.32 per 1,000 q | $3.62 per 1,000 q |
| Tool calls per question (search / inspect_corpus) | 2.7 / 0.17 | 4.7 / 0.28 | 6.8 / 0.31 |
| **Complexity** — own lines of code (no blanks/comments/docstrings) | 765 | 463 | 534 |
| Complexity — moving parts | 11 graph nodes, 6 hand-written prompts parsed as text/JSON, fixed retry budget, interrupt() + SQLite checkpointer | 1 orchestrator + 4 agents, 4 tools, 5 typed outputs, 2 output validators; no checkpointing (a pause can't survive a restart) | 9 graph nodes, 4 agents, 3 tools, typed outputs; interrupt() + SQLite checkpointer kept |
| Runs / crashed runs / unscored answers | 30 / 0 / 0 | 30 / 0 / 0 | 30 / 0 / 0 |

### Correctness by category

| category | n | A · LangGraph | B · Pydantic AI | C · Hybrid |
|---|---|---|---|---|
| clear | 60 | 73% | 86% | 88% |
| ambiguous | 30 | 26% | 61% | 59% |
| no_answer | 30 | 100% | 96% | 97% |
| complex | 30 | 23% | 51% | 50% |
| needs_human | 30 | 3% | 22% | 16% |

### Correctness by where the answer is hidden

| where the answer is hidden | n | A · LangGraph | B · Pydantic AI | C · Hybrid |
|---|---|---|---|---|
| pdf_table | 27 | 85% | 78% | 85% |
| pdf_prose | 0 | n/a | n/a | n/a |
| docx | 12 | 33% | 46% | 37% |
| pptx | 9 | 56% | 100% | 100% |
| image | 24 | 49% | 78% | 76% |
| xlsx | 18 | 16% | 28% | 23% |
| multi | 90 | 48% | 68% | 67% |

### Correctness by field

| field | n | A · LangGraph | B · Pydantic AI | C · Hybrid |
|---|---|---|---|---|
| fuel | 90 | 50% | 67% | 68% |
| oil | 90 | 49% | 66% | 65% |

Judge model: `gpt-4o`; agents' model: `gpt-4o-mini`. Repeats: 3. Questions per variant per repeat: 60.

## Wiring checks
- A · LangGraph: 492 searches (389 narrowed by doc_ids), 30 inspect_corpus calls, 34 human escalations.
- B · Pydantic AI: 841 searches (500 narrowed by doc_ids), 50 inspect_corpus calls, 42 human escalations.
- C · Hybrid: 1233 searches (576 narrowed by doc_ids), 56 inspect_corpus calls, 21 human escalations.

## Dataset audit
- 87 key facts found in the index, 17 'no answer' absences confirmed.
