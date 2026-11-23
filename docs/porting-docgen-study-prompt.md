# Prompt: bring the docgen agent study into the work repo

> Paste everything below the line into Claude Code, started inside the **work repo**.
> Replace `<REFERENCE_REPO>` with the path (or clone URL) of this repo first.

---

## Context

I have two copies of the same project:

- **The work repo** (where you are running). It was forked from the reference repo about two months ago. Since then the **RAG agent part has moved far ahead** here: for example, the RAG agent already has an inspect-image tool, and the frontend, authentication and deployment are different. It runs on **AWS Bedrock** (Claude models). **The docgen part has not moved** here.
- **The reference repo**, at `<REFERENCE_REPO>`, branch `feature/agent-comparison-eval`. On that branch I compared three designs of docgen's answering agent, tuned them over three rounds and measured them. **That study is finished.** You are not redoing it.

**Your job:** implement the study's results in the work repo, adapted to what the work repo already has. When you are done:

1. **All three designs are available in docgen, and LangGraph is the default:**
   - **A, LangGraph** (`docgen/graph.py`): fixed steps, decided by the code. The least expensive.
   - **B, Pydantic AI** (`docgen/pydantic_agent.py`): the agent has full control and chooses its own steps and tools.
   - **C, Hybrid** (`docgen/hybrid_graph.py`): half control. It uses LangGraph's fixed steps, with a Pydantic AI agent at each step.
2. **The design is chosen in the frontend's docgen configuration panel**, with each option clearly explained (see "The design choice in the frontend" below).
3. **Each design runs its final configuration from the study**, translated to Bedrock models (see "Final configurations" below).
4. **The evaluation is ready to run but not run.** One command (one button) runs it. There is also a description that lets an LLM agent run it when asked.

## How to work on this task

- **This overrides the work repo's Teaching Contract for this task only.** Don't stop to explain options or wait for my "go" between steps, and don't explain each step as you go. Work through everything, then give me **one explanation at the end**. Stop early only if you hit a real blocker that needs a decision only I can make, for example a model I don't have access to.
- **Don't run the evaluation or anything that calls Bedrock.** I already ran the study. Only run the unit tests that use fakes and make no model calls, to check that the port works.
- **The reference repo is read-only.** Read its files, `git log` and `git diff` as much as you need, but never write, commit or push to it.
- **Branches:** work on a feature branch in the work repo, never on main. Commit in small, coherent steps, and push at the end.
- **Secrets:** never print, log or commit them. When you need to check a setting in an env file, show only the variable name and mask the value.
- **Port behaviour, not files.** Where the work repo already has something that does the job, reuse it and adapt the study's code to it, instead of adding a second copy. The obvious case: docgen's `inspect_image` tool must go through the work repo's existing image tool or vision provider. Use the same judgment for the provider factory, tracing, the keyword store, the retriever and the frontend.
- **Never put dataset values in prompts or tool messages.** Every prompt, rule and tool message must be written for documents in general. If you quote a value from the test set (a sample id, a limit, "Withdrawn"), the agent gets the answer for free and any later evaluation means nothing.

## What to read in the reference repo

| File | Why |
|---|---|
| `CLAUDE.md` (Project Map, the `docgen/` and `evaluation/` rows) | Map of every docgen module and of the comparison harness |
| `docs/technical-decisions.md` (the sections added on the branch, especially §23) | Why each design choice was made |
| `docs/agent-comparison-round2.md` | Every tuning step, kept or dropped, and why |
| `data/eval/agent-comparison/README.md` | The dataset, the question types, how a comparison runs |
| `src/multimodal_rag/docgen/enhancements.py` | Every switch, with the reason it exists |
| `data/eval/agent-comparison/results/evolution/log.json` | Every measured step: its switches, models and scores |
| `data/eval/agent-comparison/round3_final.sh`, `round3_extra.sh` | The final runs' exact commands, and the one-command, resumable script pattern to reuse |

The whole study is `git -C <REFERENCE_REPO> log main..feature/agent-comparison-eval`, 28 commits from `f60c9dc` to `2c9f85c`. It starts from `main` at `8d2583e`. The commit messages say what changed and why. `git diff --stat main..feature/agent-comparison-eval` lists every changed file.

**First, find out what the work repo already has.** Compare the work repo with reference `main` (`8d2583e`) and the branch, file by file, before writing code. The port depends on that comparison.

## What to implement

### 1. Shared plumbing

Port what the docgen work needs below the docgen layer, fitted into the work repo's own modules:
- The `llm_temperature` and `prompt_source` settings.
- LLM request timeouts.
- Per-model usage metering: `usage_meter.py`. Tokens are counted per model and priced per model; check that the Bedrock model names get a price, and add a price table if `litellm` has none for them.
- Named model calls in Langfuse: `tracing.labelled_model_call`.
- `KeywordStore.scan_chunks`.
- Retriever `doc_ids` scoping.
- Per-step model clients (`llm_from_override`).
- A Pydantic AI model adapter for Bedrock. Use pydantic-ai's Bedrock support, or wrap the work repo's provider. Don't use the reference's OpenAI-compatible adapter as it is.

### 2. The docgen tools

`docgen/tools.py` (`DocgenTools`) records every call as a `ToolEvent` and holds four tools:
- **`inspect_corpus`** (`corpus.py`).
- **`doc_ids`-scoped search.**
- **`query_table`** (`table_query.py`). Port it with its latest behaviour from commits `724aa64` and `2c9f85c`:
  - The first line is always "N of M rows matched…". `graph.py` checks for "0 of …".
  - A sort column that doesn't exist is ignored, with a note, instead of refusing the whole query.
  - A cut-off result says the other rows were not read and suggests a filter.
  - A zero-match result explains why.
  - The LangGraph retry planner sees the whole status paragraph, not only its first line.
- **`inspect_image`**, routed through the work repo's existing image tool.

### 3. Design A: the LangGraph enhancements

Port these:
- `enhancements.py`: all the switches, off by default.
- `guidance.py`.
- `nodes/clarify.py`.
- Search-plan v2 in `nodes/answering.py`: multi-search, table queries, image questions.
- The strict, hint-aware validator.
- The focused four-part escalation note (`state.EscalationNote`).
- `answer_after_hint`, with the unverified answer (`accepted_by="unverified"`).
- `explore_retries` and `doubt_not_found`.
- `keep_doubt_note` in harmonize.
- `build_graph(step_llms=...)`.

Port the dropped switches (`answer_rules`, `guided_search`) as switches that stay off.

### 4. Designs B and C

Port these:
- `docgen/agents/`: answerer, validator with its 40-chunk evidence window, escalation writer, harmonizer, typed outputs.
- `docgen/pydantic_agent.py`.
- `docgen/hybrid_graph.py`.
- The Pydantic AI OpenTelemetry tracing.
- The `pydantic-ai` dependency.

**In the reference repo, B and C only run inside the evaluation harness** (`evaluation/agent_comparison/variants.py`). Here they must also run from the docgen API and CLI, through the same endpoints as A.

- **C** is a LangGraph graph with a checkpointer, so it pauses and resumes like A.
- **B has no checkpointer.** Its `ask_human` blocks the run until the person answers, so a pause does not survive a restart. Implement B's human channel for the web, for example a worker thread that waits for the resume call. Make sure the API and UI handle B honestly: a restart during a pause loses the run, and the UI must say so.

### 5. Readable Langfuse traces

Port `docgen/node_tracing.py` and wire it into the graphs:
- One `question <id>` block per question.
- Each step says in words what it decided.
- Rejections and escalations are marked WARNING.
- Model calls are named by purpose.
- `question_span_ids()` lets the eval attach the grader's verdict.
- Include the last fix: a draft kept with a warning after its final rejection shows "rejected (n): answer kept with a warning", not "accepted".

### 6. The design choice in the frontend

**Backend:**
- `POST /docgen/runs` takes an optional `design` field: `langgraph`, `pydantic` or `hybrid`.
- When it's missing, the default comes from settings. The default is `langgraph`.
- The run's design is stored with the run and returned by `GET /docgen/runs/{thread_id}`.

**Frontend** (the work repo's docgen configuration panel): add a design selector, defaulting to LangGraph, with a short, clear description under each option:

| Option | Label | Description |
|---|---|---|
| **LangGraph** (default) | Recommended, least expensive | Fixed steps decided by the code: plan, search, write, check. Predictable cost. Can pause for hours waiting for you and resume after a restart. |
| **Pydantic AI** | Full agent control, most expensive | The agent chooses its own steps and tools for each question. Most flexible, most exploratory. A pause waiting for you does not survive a restart. |
| **Hybrid** | Half control, expensive | LangGraph's fixed steps, with an agent at each step and answers in a strict format. Pauses and resumes like LangGraph. |

Also show in the UI:
- The four-part escalation message (what was searched, what was found, why it's not enough, the question).
- The "not fully confirmed" status of an unverified answer.

### 7. Final configurations, on Bedrock

The study used OpenAI models. On Bedrock:
- **Strong model:** `gpt-4.1` becomes **Claude Sonnet**.
- **Light model:** `gpt-4o-mini` becomes **Claude Haiku**.
- **Judge:** `gpt-4o` becomes **Claude Sonnet** at temperature 0.

Use the Bedrock model IDs or inference profiles the work repo already uses. Make them settings, not hard-coded strings.

**A, LangGraph (default):**
- **Switches:** `strict_validator`, `multi_search`, `doubt_not_found`, `image_tool`, `table_tool`, `explore_retries`, `clarify_first`, `hint_to_validator`, `focused_escalation`, `answer_after_hint`.
- **Models:** Sonnet for the `plan` and `write` steps (`step_llms`). Haiku for every other step (clarify, plan_retry, check, note, harmonize) and for vision.
- **Temperature:** 0.

**B, Pydantic AI:**
- **Switches:** `strict_validator`, `image_tool`, `table_tool`, `clarify_first`, `hint_to_validator`, `focused_escalation`, `answer_after_hint`.
- **Models:** Sonnet everywhere, vision included.

**C, Hybrid:**
- **Switches:** the same as B.
- **Models:** Sonnet everywhere, vision included.

Each design's configuration must be **what production docgen actually runs** when that design is chosen. The reference repo never did this: its API and CLI still start docgen with every switch off. Put each configuration in settings, with these as the defaults, so a deployment can change them without a code change.

### 8. Tests, ready to run

Port and adapt the reference tests for everything above:
- `tests/docgen/test_tools.py`, `test_table_query.py`, `test_corpus.py`.
- `test_enhanced_graph.py`, `test_round3_switches.py`, `test_node_tracing.py`.
- `tests/docgen/agents/`.
- The changes to `test_graph.py`, `test_validation.py` and `test_checkpointer.py`.
- `tests/evaluation/agent_comparison/`.

Add tests for:
- The new `design` field in the API.
- B's web human channel.
- The frontend selector, in whatever test setup the work repo's frontend uses.

Run only the tests that use fakes and make no model calls.

### 9. The evaluation: one command, plus a description for an agent

**Dataset.** Copy these files as they are:
- `data/eval/agent-comparison/fuel/`
- `data/eval/agent-comparison/oil/`
- `comparison_qa.json`. This version includes the fixed `oil-d4-q2` answer key.
- The README.

Don't regenerate them: `dataset.build --force` changes every file's bytes.

**Harness.** Port `evaluation/agent_comparison/`:
- The dataset generator, for reference.
- `audit.py`, `corpus_setup.py`, `briefs.py`, `human.py` (the simulated person), `facts.py`, `scoring.py`, `metrics.py`, `analysis.py`, `report.py`, `variants.py`, `run.py`, `tune.py`, `evolution_report.py`.

Adapt them to Bedrock and to the work repo's ingestion and settings. The harness must force `PROMPT_SOURCE=code`.

Copy the reference `results/evolution/log.json` as history. New runs must be clearly named as the work repo's own, for example with a `W-` prefix. Reference numbers came from OpenAI models and won't match Bedrock runs exactly, so label them as reference, not as targets.

**One command.** Add one script, modelled on reference `round3_final.sh`. It is the "button":
- One command runs the whole evaluation: ingest the dataset into its own collection if needed, run the answerability audit and stop if it fails, run the chosen designs, score them, and write the report.
- **Options:**
  - Design: `langgraph`, `pydantic`, `hybrid` or `all`. Default: `langgraph`.
  - Split: `held_out`, `dev` or `all`. Default: `held_out`.
  - Number of passes. Default: 1.
- **Defaults:** each design's final configuration from section 7.
- **Resumable:** a run already in the log is skipped, so after a stop you just run it again.
- **Before starting:** it prints what it will run and an estimated cost.
- If the work repo has a task runner (`make`, `just`, npm scripts), also expose it there.

**Description for an agent.** Add a description that lets an LLM agent run the evaluation when asked, as a Claude Code skill, for example `.claude/skills/docgen-eval/SKILL.md`. Also add a short section in the work repo's `CLAUDE.md` Project Map pointing to it. It must say:
- When to run the evaluation: after a change to docgen prompts, tools, switches or models.
- The exact command and options.
- The prerequisites: the store running, Bedrock credentials, the dataset ingested.
- The estimated time and cost per design.
- The rules:
  - Ask the user before any paid run.
  - Run one pass by default.
  - A difference under about 5 points may be noise.
  - Use `PROMPT_SOURCE=code`.
  - Never run the test suite or a second ingestion at the same time, because the store can time out.
- How to read the report and compare against an earlier run (`--against`).

### 10. One document with the whole study

Create **`docs/docgen-agent-study.md`** in the work repo. It must hold the complete study in one place, so that someone who never saw the reference repo can understand it, quote it and defend the design choice. Write it in plain English, with tables, and with one diagram per design drawn from the real wiring.

Build it from these reference sources:
- `docs/agent-comparison-round2.md`
- `docs/technical-decisions.md` §23
- `data/eval/agent-comparison/README.md`
- `results/evolution/log.json`. Every step, with its switches, models, note and kept-or-dropped decision.
- The commit messages of the 28 study commits.
- The per-run folders under `results/`.

Use the facts below for whatever the reference docs don't cover, mainly round 3 and the failure analysis.

**Sections, in this order:**

1. **The problem.** Answering a list of questions about a supplier dossier (a PDF report, a DOCX declaration, a PPTX deck, a scanned certificate, a 2,700 to 4,000-row XLSX log) against a reference specification. Explain why a plain RAG isn't enough: some values exist in one place only, and some questions need a fact only the person asking knows.
2. **The three designs:** what each one is, and who decides the steps.
3. **The tools:** `inspect_corpus`, scoped search, `query_table`, `inspect_image`, `ask_human`.
4. **The dataset:**
   - Synthetic and fictional fuel and oil, in 12 folders: 2 reference sets and 10 dossiers.
   - 60 questions, 6 per dossier: 2 clear, plus one each of ambiguous, no answer, complex and needs-a-human.
   - Tuning set: dossiers 1 to 3 (36 questions). Unseen set: dossiers 4 and 5 (24 questions).
   - The simulated person, and the answerability audit.
5. **Scoring:**
   - A judge model compares each answer with the expert answer, from 0 to 1.
   - Code checks key-fact recall.
   - An error labeller decides confidently wrong and right decision.
   - Counters track asking the person, needless asks, time and cost.
   - The cost method: tokens times list price, judge excluded.
6. **The fair-test rules:**
   - Tune, then test on unseen dossiers.
   - One switch at a time, kept or dropped with the reason.
   - No domain hints in prompts.
   - Noise is about ±5 points.
   - One pass per run to save cost.
7. **Round 1, out of the box.** gpt-4o-mini, 3 repeats, unseen dossiers.

   | Design | Correct | Confidently wrong | List price per 1,000 questions |
   |---|---|---|---|
   | LangGraph | 52% | 11% | $1.07 |
   | Pydantic AI | 66% | 29% | $2.66 |
   | Hybrid | 66% | 22% | $2.89 |

8. **Round 2, one switch at a time.**
   - Every step for each design (A1–A11, B1–B4, C1–C4), with its score and the reason it was kept or dropped. Take these from `agent-comparison-round2.md` and `log.json`.
   - The unseen-dossier results:

   | Design | Correct | Confidently wrong | List price per 1,000 questions |
   |---|---|---|---|
   | LangGraph | 66% | 14% | $1.40 |
   | Pydantic AI | 71% | 12.5% | $9.57 |
   | Hybrid | 66% | 11% | $5.41 |

9. **Round 3, a stronger model where it counts.**
   - **Each round-2 design moved to gpt-4.1 everywhere**, unseen dossiers:

     | Design | Correct | List price per 1,000 questions |
     |---|---|---|
     | LangGraph | 87.1% | $16.5 |
     | Pydantic AI | 86.7% | $112.5 |
     | Hybrid | 90.8% | $137.5 |

   - **LangGraph model mixes on the tuning set**, one pass each:

     | Run | Setup | Correct | List price per 1,000 questions |
     |---|---|---|---|
     | L0 | gpt-4o-mini everywhere | 55% | $2.6 |
     | L1 | gpt-4.1 everywhere | 74% | $27.3 |
     | L2 | gpt-4.1 to write and check | 68% | $12.6 |
     | L3 | gpt-4.1 to plan and write | 76% (confidently wrong 3%) | $22.2 |
     | L4 | L3 + `hint_to_validator` + `focused_escalation` | 81% | $22.3 |
     | L5 | L4 + `answer_after_hint` | 79% | $21.0 |
     | L6 | L5 + keep the doubt note through harmonize | 84% (confidently wrong 5 of 36) | $19.2 |

   - Explain the three round-3c fixes, and the code fix that keeps the doubt note.

10. **Final results on the unseen dossiers:**

    | Design | Correct | Confidently wrong | Asked when needed | Asked needlessly | Seconds per question | List price per 1,000 questions | Survives a restart while paused |
    |---|---|---|---|---|---|---|---|
    | LangGraph, final setup, 3 passes | 88.9% (89.2, 88.8, 88.8) | 4 of 72, 3 of them with the warning | 100% | 6 of 36 | about 19 | about $18.8 | Yes |
    | Pydantic AI, 1 pass | 88.8% | 2 of 24 | 100% | 0 of 12 | 23 | $169.8 | No |
    | Hybrid, 1 pass | 86.7% | 0 of 24 | 100% | 1 of 12 | 26 | $157.6 | Yes |

    The real bill was about 60% of list price ($5.30 against $8.34 for the three final runs), because of the cached-input discount.
11. **Failure analysis: LangGraph's 4 confidently wrong answers come from 3 causes.**
    - **ME-5521 sampling log, 2 passes.** The agent read only the 20 newest of tank T-4's 650 rows, sorted by date, instead of filtering on the value. The failing sample, ranked 164th from the newest, was never seen. The cheap checker rejected the draft for an unrelated reason, and the draft was kept with a warning that pointed at the wrong thing.
    - **Conductex 9 additive, 1 pass.** A sort on a "Date" column the register doesn't have made `query_table` refuse the whole query, and the agent concluded "not listed". Earlier, correct "Withdrawn" drafts had been rejected 3 times by the checker, which caused a needless question to the person.
    - **KO-4410 oil, 1 pass.** The agent didn't open the scanned approved-oils list, relied on the scan's extracted text, and wrongly said "not approved". The checker accepted it.
    - **The fixes made after the runs:** the table tool now ignores an unknown sort column and says so, and says when rows were not read. The Langfuse label now says "answer kept with a warning". These fixes were not measured.
12. **Recommendation:** LangGraph as the default. Same accuracy at about an eighth of the cost, it survives restarts, and its fixed path is easier to test and trace. When to choose Pydantic AI or the hybrid instead.
13. **Limits and next steps:**
    - Synthetic data.
    - Few passes per score.
    - A single automatic judge.
    - The cheap checker is the weak point, and a stronger check step is the next lever.
14. **The move to Bedrock in the work repo:**
    - The model mapping: gpt-4.1 → Sonnet, gpt-4o-mini → Haiku, judge → Sonnet.
    - The numbers above were measured on OpenAI models and have not been re-measured on Bedrock.
    - The exact command to re-measure them.

## Traps already found in the study

- **Stale prompts from Langfuse.** `tracing.get_rendered_prompt()` serves Langfuse's stored "production" prompt, seeded from the code the first time. A later code edit is silently ignored. The evaluation must use `PROMPT_SOURCE=code`.
- **Temperature 0 on its own** makes every retry repeat the same failing search plan. That's why `explore_retries` re-plans at 0.7.
- **The harmonize step dropped the "not fully confirmed" note.** `keep_doubt_note` puts it back.
- **A strict checker that doesn't see the person's reply** rejects answers that correctly use it. That's why `hint_to_validator` exists.
- **Zero-match table explanations** go only to the retry planner, never into the draft's evidence.
- **Langfuse spans held open across a thread or generator boundary** can break silently. See reference `docs/technical-decisions.md` §13.
- **Pydantic AI usage limits:** don't share one `RunUsage` across nested agent runs. See the comment in reference `docgen/agents/answerer.py`.
- **Costs are list price:** the harness multiplies tokens by list price, with no cached-input discount and without the judge. In the study, the real bill was about 60% of that. Say so wherever cost is shown.

## The one explanation at the end

When everything is committed and pushed, give me one explanation, in plain English, that covers:
1. What already existed in the work repo, and what you reused or adapted instead of copying, with the inspect-image tool first.
2. Where each piece now lives: the three designs, their configurations, the API field, the frontend selector, the tools, the traces, the evaluation script, the agent description and `docs/docgen-agent-study.md`.
3. The Bedrock model mapping you used, and where to change it.
4. Anything you could not port, or ported differently, and why.
5. The unit test results, and the exact command to run the evaluation when I decide to.
