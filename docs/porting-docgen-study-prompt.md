# Prompt: bring the docgen agent study into the work repo

> Paste everything below the line into Claude Code, started inside the **work repo**.
> Replace `<REFERENCE_REPO>` with the path (or clone URL) of this repo first.

---

## Who you are working for, and what this is

I have two copies of the same project:

- **The work repo** (where you are running). It was forked from the reference repo about two months ago. Since then the **RAG agent part has moved far ahead** here: for example, the RAG agent already has an inspect-image tool, and there is a different frontend, authentication and deployment. **The docgen part has not moved** here.
- **The reference repo**, at `<REFERENCE_REPO>`, branch `feature/agent-comparison-eval`. On that branch I ran a long study of docgen, the document-generation workflow. I built three designs of its answering agent, tuned them over three rounds, measured them on a synthetic test set, and picked one.

**Your job:** bring that docgen study into the work repo. When you are done, two things must be true:

1. Production docgen in the work repo runs the **recommended setup** (described below), the same way it does in the reference repo.
2. The evaluation harness in the work repo **reproduces the reference results within noise** (about ±5 points), using the same dataset, the same models and the same commands.

This is a port of **behaviour**, not a blind copy of files. The work repo has its own structure now. Where it already has something that does the job, reuse it and adapt the study's code to it, instead of adding a second copy. The inspect-image tool is the obvious example: the docgen `inspect_image` tool must go through the work repo's existing image tool or vision provider, not a duplicate one.

## Ground rules

- **The reference repo is read-only.** Never write, commit or push to it. Read its files, `git log` and `git diff` as much as you need.
- **Follow the work repo's `CLAUDE.md` Teaching Contract.** For every phase below:
  1. Explain the options and your recommendation.
  2. Wait for my explicit "go".
  3. Implement it in small commits.
  4. Explain what you built: the concepts first, then the code with file and line references, then the decisions and failure modes.

  Use plain English throughout.
- **Branches:** work on a feature branch, never on main. Commit and push at the end of every phase.
- **Secrets:** never print, log or commit them. When you need to check a setting in an env file, print only the variable name and mask the value.
- **Paid runs:**
  - Ask me before every run that calls a paid model, and give me its estimated cost.
  - Run each evaluation once (`--repeats 1`), never 3 times, unless I say so.
  - When a difference is under about 5 points, say that it may be noise.
- **Never put dataset values in prompts or tool messages.** Every prompt, rule and tool message must be written for documents in general. If you quote a real value from the test set (a sample id, a limit, "Withdrawn") in a prompt or tool message, the agent gets the answer for free and the scores mean nothing. I made exactly this mistake once during the study.

## What to read in the reference repo first

Read these before you plan anything:

| File | Why |
|---|---|
| `CLAUDE.md` (Project Map, the `docgen/` and `evaluation/` rows) | Map of every docgen module and of the comparison harness |
| `docs/technical-decisions.md` (the sections added on the branch, especially §23) | Why each design choice was made |
| `docs/agent-comparison-round2.md` | Round 2: every tuning step, kept or dropped, and why |
| `data/eval/agent-comparison/README.md` | The dataset, the question types, how a comparison runs |
| `src/multimodal_rag/docgen/enhancements.py` | Every switch, with the reason it exists |
| `data/eval/agent-comparison/results/evolution/log.json` | Every measured step: its switches, models, temperature and scores |
| `data/eval/agent-comparison/round3_final.sh`, `round3_extra.sh` | The exact commands of the final runs |

The whole study is `git -C <REFERENCE_REPO> log main..feature/agent-comparison-eval`, which is 28 commits from `f60c9dc` to `2c9f85c`. The branch point is `main` at `8d2583e`. To see every changed file:

```
git -C <REFERENCE_REPO> diff --stat main..feature/agent-comparison-eval
```

Read the commit messages: each one says what changed and why.

## The recommended setup (what "the same results" means)

This is design **A, LangGraph** (`docgen/graph.py`), configured as follows.

**Switches on:**
- `strict_validator`
- `multi_search`
- `doubt_not_found`
- `image_tool`
- `table_tool`
- `explore_retries`
- `clarify_first`
- `hint_to_validator`
- `focused_escalation`
- `answer_after_hint`

**Models:**
- `gpt-4.1` for the `plan` and `write` steps only, through `build_graph(step_llms=...)`.
- `gpt-4o-mini` for every other step (clarify, plan_retry, check, note, harmonize) and for vision.
- `LLM_TEMPERATURE=0`, with `explore_retries` re-planning a rejected attempt at 0.7.

**Code fixes that are not switches:**
- The harmonize step keeps the "Not fully confirmed" note (`guidance.keep_doubt_note`).
- The table tool fixes from commits `724aa64` and `2c9f85c`.
- The Langfuse "answer kept with a warning" label.

**Retrieval and judging (must match):**
- Embeddings: `text-embedding-3-small`.
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Judge: `gpt-4o` at temperature 0. Its cost is not counted.
- Evaluation runs use the code's prompts (`PROMPT_SOURCE=code`).

**Reference command** (from `round3_final.sh`):

```
LLM_TEMPERATURE=0 uv run python -m multimodal_rag.evaluation.agent_comparison.tune \
  --name <name> --design langgraph --split held_out --repeats 1 \
  --enh strict_validator,multi_search,doubt_not_found,image_tool,table_tool,explore_retries,clarify_first,hint_to_validator,focused_escalation,answer_after_hint \
  --strong-model gpt-4.1 --strong-steps plan,write --against R3-L-final-held-out
```

**Reference results on the 24 held-out questions (the unseen dossiers):**

| Measure | Pass 1 | Pass 2 | Pass 3 | Mean |
|---|---|---|---|---|
| Correctness | 89.2% | 88.8% | 88.8% | **88.9%** |
| Confidently wrong | 0 | 2 | 2 | 4 of 72, 3 of them with the warning |
| Asked the person needlessly | 3 | 2 | 1 | 6 of 36 |
| Asked when the question needed it | 100% | 100% | 100% | 100% |
| Seconds per question | 19.5 | 17.6 | 19.1 | about 19 |
| List price per 1,000 questions | $19.9 | $16.3 | $20.2 | about $19 |

- **Real cost:** the real bill was about 60% of list price, because of the cached-input discount.
- **On the tuning set** (`--split dev`, run `R3-L6-keep-doubt-note`): 84.2% correct, 5 of 36 confidently wrong.
- **The table-tool and trace-label fixes (`724aa64`, `2c9f85c`) came after these runs and were never measured.** They target the failures on `fuel-d4-q6` and `fuel-d5-q5`, so expect the same score or slightly better, not worse.

**For the other two designs** (only if we reproduce the full comparison; see phase 7). Both ran with `LLM_MODEL=gpt-4.1 VISION_MODEL=gpt-4.1`, switches `strict_validator,image_tool,table_tool,clarify_first` plus the three round-3c fixes, one pass each:

| Design | Correct | Confidently wrong | List price per 1,000 questions |
|---|---|---|---|
| B, Pydantic AI | 88.8% | 2 of 24 | $170 |
| C, Hybrid | 86.7% | 0 of 24 | $158 |

### What can stop the results from matching

Tell me early if any of these differ in the work repo, because each one changes the scores:

1. **Models.** If the work repo cannot reach `gpt-4.1`, `gpt-4o-mini`, `gpt-4o` or `text-embedding-3-small` (for example, an air-gapped server profile with internal models), the numbers will not match. Ask me which endpoint and models to use for the evaluation.
2. **Ingestion.** If the RAG side changed how documents are parsed, chunked, summarised or embedded (for example, table summaries, new parsers, other chunk sizes), retrieval will differ. The study's `audit.py` (the answerability audit) checks that every key fact is still findable in the index. Run it right after ingesting, and report anything it flags before any paid run.
3. **Retrieval defaults.** The method, top-k and reranking settings docgen uses must match the reference's defaults, or be set explicitly to them for the evaluation.

## Phases

Each phase follows the same loop: explain, wait for "go", implement, test, commit and push, explain.

### Phase 0: survey and mapping (no code)

Compare the work repo with the reference repo's `main` (`8d2583e`) and with the branch.

For every file in the branch's diff, say whether the work repo has it unchanged, has it changed, or doesn't have it. Name the work repo's equivalent where there is one. Pay special attention to:
- The vision provider and the RAG agent's inspect-image tool.
- How tables are ingested and stored (the table tool rebuilds a spreadsheet from its 30-row markdown chunks).
- The keyword store: the study added `scan_chunks`.
- The retriever's `doc_ids` scoping.
- The provider factory: `llm_from_override` and per-model clients.
- `tracing.py` and how Langfuse is set up (self-hosted, cloud, or blocked).
- `config.py` settings.
- The docgen API schemas and the frontend that shows docgen. The study added `accepted_by="unverified"` and the four-part escalation `message`, and the work repo's frontend may not be Streamlit.

Also list the models and endpoints the work repo can actually use.

Deliver a mapping table and a phase plan adapted to what you found, then stop.

### Phase 1: shared plumbing

From the branch, port what the docgen work needs below the docgen layer:
- The `llm_temperature` and `prompt_source` settings.
- The 90-second LLM request timeouts.
- Per-model usage metering: `usage_meter.py`, where tokens are counted per model and priced per model.
- Named model calls in Langfuse: `tracing.labelled_model_call`.
- `KeywordStore.scan_chunks`.
- Retriever `doc_ids` scoping.
- Any provider-factory changes the later phases need.

Fit each one into the work repo's existing modules.

### Phase 2: the docgen tools

`docgen/tools.py` (`DocgenTools`, which records every call as a `ToolEvent`) holds:
- `inspect_corpus` (`corpus.py`).
- `doc_ids`-scoped search.
- `query_table` (`table_query.py`).
- `inspect_image`.

**For `inspect_image`:** route it through the work repo's existing image tool or vision provider. Keep the docgen interface, the recording and the evidence wrapping (`as_evidence`).

**Port `query_table` with its latest behaviour:**
- The first line is always "N of M rows matched…". `graph.py` checks for "0 of …".
- A sort column that doesn't exist is ignored, with a note, instead of refusing the whole query.
- A cut-off result says the other rows were not read and suggests a filter.
- A zero-match result explains why, with real example values from the table, not from the eval.
- The LangGraph retry planner sees the whole status paragraph, not only its first line.

Port the tests too: `test_tools.py`, `test_table_query.py`, `test_corpus.py`.

### Phase 3: the LangGraph enhancements

Port these:
- `enhancements.py`: all the switches, off by default.
- `guidance.py`.
- `nodes/clarify.py`.
- The search-plan v2 in `nodes/answering.py`: multi-search, table queries, image questions.
- The strict and hint-aware validator (`validation.py`).
- The focused four-part escalation note (`nodes/escalation.py`, `state.EscalationNote`).
- `answer_after_hint`, with the unverified answer and `guidance.unverified`.
- `explore_retries` and `doubt_not_found`.
- `keep_doubt_note` in harmonize.
- `build_graph(step_llms=...)`.
- The state and API-schema changes, and showing the escalation message and the "unverified" status in the work repo's docgen UI.

**Switches that were dropped in the study** (`answer_rules`, `guided_search`): port them as switches that stay off, so that every logged step can be re-run. If you think they're not worth porting, tell me why and skip them.

Port the tests: `test_enhanced_graph.py`, `test_round3_switches.py`, and the changes to `test_graph.py`, `test_validation.py` and `test_checkpointer.py`.

### Phase 4: readable Langfuse traces

Port `docgen/node_tracing.py` and wire it into the graph:
- One `question <id>` block per question.
- Each step says in words what it decided.
- Rejections and escalations are marked WARNING.
- Model calls are named by purpose.
- `question_span_ids()` lets the eval attach the grader's verdict.
- Include the last fix: a draft kept with a warning after its final rejection must show "rejected (n): answer kept with a warning", not "accepted".

Test it with `test_node_tracing.py`. The unit tests can't see a broken span, so also check one real run's trace in the work repo's Langfuse.

### Phase 5: make the recommended setup the production default

**The reference repo never did this.** Its API and CLI still call `build_graph` with no switches and one model. In the work repo, make the recommended setup what production docgen runs:
- The switches.
- The strong model for `plan` and `write`.
- Temperature 0.

Make each of these a setting, so a server with different models can change them without a code change. Explain the options before coding (settings shape, defaults per env profile, how the API, CLI and docgen eval pick them up).

### Phase 6: the evaluation harness and the dataset

**Copy the dataset files as they are:**
- `data/eval/agent-comparison/fuel/`
- `data/eval/agent-comparison/oil/`
- `comparison_qa.json`. This version includes the fixed `oil-d4-q2` answer key (`22f2a74`, `c653dfe`).
- The README.

Do not regenerate them with `dataset.build --force`. That changes every file's bytes and the results would no longer be comparable.

**Port the `evaluation/agent_comparison/` package:**
- The dataset generator, for reference.
- `audit.py`, `corpus_setup.py`, `briefs.py`, `human.py` (the simulated person), `facts.py`, `scoring.py`, `metrics.py`, `analysis.py`, `report.py`, `variants.py`, `run.py`, `tune.py`, `evolution_report.py`.
- Their tests.

**Copy the reference `results/evolution/log.json`** as history, so that `--against R3-L-final-held-out` compares a new run with the reference run. Name new runs so they are clearly the work repo's own, for example with a `W-` prefix.

The harness must force `PROMPT_SOURCE=code`. See the trap below.

**Before any paid run:**
1. Ingest into the `docgen_agent_comparison` collection. This takes about one hour the first time and is idempotent after.
2. Run the answerability audit and report the result.

### Phase 7 (ask me first): designs B and C

These are needed only to reproduce the full three-way comparison:
- `docgen/agents/`, including its validator's 40-chunk evidence window (`817b762`).
- `docgen/pydantic_agent.py`
- `docgen/hybrid_graph.py`
- `providers/pydantic_ai_model.py`
- The Pydantic AI OpenTelemetry tracing.
- The `pydantic-ai` dependency.

A held-out pass of B or C on gpt-4.1 costs about $4 at list price. Ask me whether I want this phase at all.

### Phase 8: verification

1. Run the full test suite.
2. With my approval, run the reference command above on `held_out`, one pass, against `R3-L-final-held-out`. That's about $0.50 at list price.
3. Report:
   - Correctness, confidently wrong, needless asks and cost per 1,000 questions, side by side with the reference numbers.
   - Every question whose score moved by 0.5 or more, with the reason from its trace.
   - Whether each difference is within noise.
4. If correctness is more than 5 points below 88.9%, stop and investigate (models, ingestion, audit, prompt source) before changing any agent code.

Finish with a short doc in the work repo's `docs/` that covers:
- What was ported, and where it lives.
- What was adapted to the work repo, and why. The inspect-image reuse goes here.
- The verification results.

## Traps already found in the study (don't rediscover them)

- **Stale prompts from Langfuse.** `tracing.get_rendered_prompt()` serves Langfuse's stored "production" prompt, seeded from the code the first time. A later edit in the code is silently ignored, and this hid three round-2 prompt edits. Evaluation runs must use `PROMPT_SOURCE=code`.
- **Temperature 0 on its own** makes every retry re-issue the same failing search plan, which cost 12 points. That's why `explore_retries` re-plans at 0.7.
- **The harmonize step dropped the "Not fully confirmed" note**, turning a flagged answer into a confident one. `keep_doubt_note` puts it back.
- **A strict checker that doesn't see the person's reply** rejects answers that correctly use it. That's why `hint_to_validator` exists.
- **Asking the person for a value or a limit** that the documents hold wastes the interruption. That's why `focused_escalation` exists.
- **Zero-match table explanations** are clutter in the draft's evidence. They go only to the retry planner.
- **Langfuse spans held open across a thread or generator boundary** can break silently. See reference `docs/technical-decisions.md` §13 and check real traces, not only the tests.
- **Elasticsearch with a small heap** (512 MB on my Mac) fails with timeouts that look like bugs if the tests or a second ingestion run during a comparison. Run one heavy job at a time.
- **Pydantic AI usage limits:** don't share one `RunUsage` across nested agent runs. See the comment in reference `docgen/agents/answerer.py`.
- **Costs are list price:** the harness multiplies tokens by list price, with no cached-input discount and without the judge. The real bill was about 60% of that. Say so wherever you report cost.

## Remaining weak point (context, not a task)

In the reference study, the next lever was **a stronger check step**. The cheap `gpt-4o-mini` checker sometimes rejected right answers, and sometimes rejected wrong answers for an unrelated reason. Don't change it as part of this port. Once verification passes, I may ask for it as a separate, measured step.
