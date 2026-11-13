# Docgen agent comparison, round 2: improving each design

After tuning, the three designs are much closer. On four dossiers never looked at during tuning, LangGraph rose from 52% to **66%** correct, Pydantic AI from 66% to **71%**, and the hybrid held at **66%**. Every design now gets its decisions right far more often, and two of them are now confidently wrong only about half as often.

The tuned LangGraph design is the cheapest by far ($1.40 per 1,000 questions, against $5.41 for the hybrid and $9.57 for Pydantic AI). It is also the best at questions that need a human: 44% right, against 12–21%. Pydantic AI is the most accurate and the most repeatable, but it costs about 7× as much and still cannot survive a restart while it waits for a human.

Round 1's report, with the designs, data, questions and method, is the shared doc "Docgen agent comparison: full report". Every number below comes from `data/eval/agent-comparison/results/evolution/` (`log.json`, plus each step's raw answers, scores and error labels).

## How the designs were improved

- **Tuning set vs held-out set.** I tuned on 6 dossiers (3 fuel and 3 oil, 36 questions) and never looked at the other 4 dossiers (24 questions) until the final comparison. If the gains are real, they should carry over to the held-out set.
- **One switch at a time.** Every enhancement is a named switch in `docgen/enhancements.py`, off by default. Each tuning step turned one switch on (two when they only work as a pair), measured it, and recorded the step as **kept** or **dropped** with the reason (`tune.py --decide`). Dropped steps stay in the log.
- **Domain comes only from the user.** Every prompt and rule is written for documents in general (`docgen/guidance.py`). What makes a run about fuel or oil is a brief written the way a user would write it (`briefs.py`). The brief never mentions variants, limits or where values are hidden.
- **Noise.** Across round 1's three repeats, a design's tuning-set score moved by about ±2 points. So a single-run change smaller than about 5 points is not evidence either way. Steps near that line were judged on their secondary effects (risk, decisions), and the important ones were run twice.
- **One judge throughout.** Halfway through, the judge (gpt-4o) was moved to temperature 0. Every earlier step was then re-scored with that judge (`tune.py --rescore`), which moved scores by 3 points at most. All numbers below use it.

## Final result: held-out dossiers, 3 repeats each

![Held-out comparison](../data/eval/agent-comparison/results/evolution/final_held_out.png)

| Held-out (24 questions × 3) | A · LangGraph | B · Pydantic AI | C · Hybrid |
| --- | --- | --- | --- |
| Correct (round 1 → tuned) | 52% → **66%** | 66% → **71%** | 66% → **66%** |
| Spread between repeats (sd) | ±4.5 | **±0.7** | ±5.4 |
| Confidently wrong | 11% → 14% | 29% → **12.5%** | 22% → **11%** |
| Right decisions / wrong decisions | 28% / 32% → 62% / 29% | 54% / 42% → 74% / 26% | 48% / 48% → **81% / 12.5%** |
| Needs-a-human: asked | 25% → **100%** | 33% → 67% | 33% → **100%** |
| Needs-a-human: right in the end | 8% → **44%** | 19% → 21% | 15% → 12% |
| Unnecessary escalations | 8% → 14% | 6% → 22% | 0% → 25% |
| Complex questions right | 33% → 58% | 62% → 78% | 50% → 79% |
| Ambiguous questions right | 21% → 24% | 59% → 60% | 70% → 48% |
| Seconds per question | 14 → 24 | 19 → 38 | 21 → 32 |
| Cost per 1,000 questions | $1.07 → **$1.40** | $2.66 → $9.57 | $2.89 → $5.41 |
| Pause for a human survives a restart | yes | no | yes |

**Reading it.**

- **Tuning generalised.** LangGraph gained 12 points on the tuning set and 14 on the held-out set, so the gains were not fitted to the questions I looked at.
- **Every design's decisions improved a lot.** The hybrid is now the most reliable decision-maker: it gets 81% of yes/no decisions right and only 12.5% wrong.
- **LangGraph's pre-search clarify step works best for questions that need a human.** The agents now ask too, but they don't turn the human's answer into a correct one.
- **The agents bought their gains with cost.** Pydantic AI now costs 3.6× round 1. Without field hints in its instructions, it explores every question more: it inspects the corpus nearly every time and runs 12–13 model requests per question.

## LangGraph's evolution (A)

![LangGraph evolution](../data/eval/agent-comparison/results/evolution/evolution_langgraph.png)

| Step | Change | Tuning-set result | Kept? | Why |
| --- | --- | --- | --- | --- |
| A1 | The user's brief | 48 → 57% | kept | Domain context alone helped. |
| A2 | Multi-search: up to 3 searches per attempt, each with its own document filter | → 61%, confidently wrong 19 → 11% | kept | A's retries were re-running the identical query. Finding more evidence was its bottleneck (round 1: 56% of evidence found). |
| A3 | Answer rules: value vs limit, every reading, general statements are not evidence | → 58%, **confidently wrong 11 → 28%** | dropped | The small model followed the rules confidently and wrongly. It compared an *after-ageing change* to a *new-oil* limit, applied a primary criterion despite quoting the alternative, and rewrote "12,310" as "12.310". |
| A4 | Doubt-not-found: a first "not in the documents" answer gets one more search | → 62% | dropped | It did fix its target (missed evidence 7 → 2), but it turned safe "not found" answers into wrong values and made one truly absent fact hallucinated. |
| A5 | `inspect_image` and `query_table` tools | → **64%** | kept | Image questions 4/5 → 5/5. Spreadsheet questions stayed 0/3: the planner wrote filters like `Conductivity < "required_conductivity_value"`. |
| A6 | The table tool explains a zero-match query; the retry planner sees each table query's outcome | → 58% | kept | The planner corrected itself (`Remarks contains "low conductivity"`, 0 → 1.0). Side effect: zero-match explanations landed in the draft's evidence as clutter, so they now go only to the retry planner. |
| A7 | Strict validator: rejects unjustified verdicts, general-statement conclusions and silent one-reading answers | → 56%, wrong decisions 62 → 25%, ambiguous 20 → 53% | kept | A large risk reduction, at flat accuracy. |
| A8 | Temperature 0 | → **45%** (2 repeats) | dropped | Runs became repeatable (1 of 36 questions differed), but at temperature 0 the planner re-issues the same failing plan: exact repeated searches went from 9% to 17%. The retry loop had been relying on randomness. |
| A9 | Temperature 0, but retries re-planned at 0.7, plus doubt-not-found to trigger them | → 58% (2 repeats) | kept | Recovered A8's loss and stayed repeatable (3 of 36 differ). Doubt-not-found works here because the exploring retry gives the second search a real chance. |
| A10 | Clarify-first: before searching, decide whether the answer depends on a fact about the requester | → **60%**, right decisions 50 → 77% | **kept: final** | Asked on 12/12 needs-a-human questions (was 8%), with 2 false alarms in 72 answers. |
| A11 | Guided search: turn the human's reply into search terms and filters | → 57% | dropped | No gain on its target (23 → 27%), at +16% cost. It also ran next to a parallel run that overloaded the store. |

## Pydantic AI's evolution (B)

![Pydantic AI evolution](../data/eval/agent-comparison/results/evolution/evolution_pydantic.png)

| Step | Change | Tuning-set result | Kept? | Why |
| --- | --- | --- | --- | --- |
| B1 | Brief + field-neutral instructions (round 1's named the tested field, which A's never did) | 67 → 68% | kept | Removing the field wording cost nothing. An earlier −8 reading was a store crash, which I re-ran (see below). Cost about 2×: the agent now inspects the corpus on nearly every question. |
| B2 | Table and image tools + strict self-validation | → 65%, confidently wrong 22 → 11%, wrong decisions 57 → 17% | kept | The same risk reduction the strict validator gave A. |
| B3 | Clarify-first instruction | → **68%**, confidently wrong **8%** | **kept: final** | Lowest risk of any B step. It did not make B ask more often (67%). |
| B4 | Temperature 0 | → 64% (2 repeats), cost +70% | dropped | At temperature 0 the agent loops on `query_table` (6.6 calls per question). It became barely more repeatable (6 of 36 questions differ) and left more questions unanswered. |

## Hybrid's evolution (C)

![Hybrid evolution](../data/eval/agent-comparison/results/evolution/evolution_hybrid.png)

| Step | Change | Tuning-set result | Kept? | Why |
| --- | --- | --- | --- | --- |
| C1 | Brief + field-neutral instructions | 66 → 64% | kept | Flat. Cost about 2×, as for B. |
| C2 | Table and image tools + strict Validator agent | → 65%, confidently wrong 17 → 8%, right decisions 43 → 75% | kept | The strict validator now rejects assumed answers, so needs-a-human questions reach the human. But that only happens after 3 rejections, and those questions then ended unanswered. |
| C3 | Clarifier agent node + doubt-not-found | → 63% | dropped | It asked on 100% of needs-a-human questions, and 45% were right after the hint. But it fired on **17** questions that didn't need a human ("which document are you referring to?"), against 2 for A's clarify step with the same rule text. |
| C3b | The clarifier's typed field now says: not knowing *which document, value or requirement* is never a reason to ask | → **67%** | **kept: final** | False alarms 17 → 1 from one sentence in the output field's description. It still asks on every needs-a-human question. Cost fell to $7.06. |
| C4 | A's repeatability trio: temperature 0, exploring retries, doubt-not-found | → 63%, cost 2×, **confidently wrong 2.8%** | dropped | The safest step of all, but it gets there mostly by answering less (9 unanswered). A "safe but slow" option, not the default. |

## What worked, and what didn't, across designs

**Worked everywhere:**

- **The strict validator** cut confidently wrong and wrong decisions in all three designs. It is the most important change in round 2, because it attacks the failure that matters most in compliance work: a confident wrong yes/no.
- **Clarify-first** made every design ask the human on (nearly) every question that needs one. In the agents it needs care: as a typed agent field it over-fires unless the field says what is *not* a reason to ask.
- **The image and table tools** fixed image-only values reliably. Spreadsheet questions improved only after the table tool learned to explain its zero-match results.

**Didn't work, and why it matters elsewhere:**

- **Detailed answer rules backfired** on a small model. Asking it to spell out value-against-limit reasoning made it assertive on wrong comparisons. Rules that *check* answers (the validator) helped; rules that *dictate* how to reason hurt.
- **Temperature 0 isn't free.** Any loop that retries the same prompt needs variation from somewhere. In the graph it had come from randomness. The fix is temperature 0 for the first try and some randomness on retries, not temperature 0 everywhere. For a tool-calling agent, temperature 0 made it loop on tools.
- **Turning a human's hint into a correct answer is still unsolved** for the agents (12–21% right after asking). Only A's pre-search clarify step gets to 44%. That's still the weakest area of every design, and probably where a stronger model will help most.

## Problems found during round 2 (and fixed)

- **Contradictory answer key.** The planted "latest iron reading" row was dated earlier than the generated rows before it, so "latest" by date and "latest" by oil hours disagreed. I fixed that one row and re-ingested only that file. Every design had scored 0% on that question in round 1.
- **Store crash misread as a result.** Two tuning runs in parallel, plus the new table tool reading whole workbooks, tripped Elasticsearch's 512 MB circuit breaker. One crashed dossier made B1 look 8 points worse; I re-ran it, and B1 was in fact +2. Fixes: smaller scan pages, one read of each workbook per run, no parallel runs.
- **The field-neutral instructions turned out not to matter** for B and C (B1 +2, C1 −1). The round-1 concern that their field wording gave them an unfair head start was reasonable to fix, but the data shows it wasn't the source of their lead.

## Recommendation

Choose from the tuned configurations, not round 1:

- **Cost and the human in the loop matter most: tuned LangGraph (A10).** 66% correct at $1.40 per 1,000 questions and 24 s per question, the best needs-a-human handling (44%), and a pause that survives a restart.
- **Decision reliability matters most: the tuned hybrid (C3b).** 81% right and 12.5% wrong yes/no decisions, the same restart-safe pause, at 4× A's cost.
- **Pydantic AI (B3) is the most accurate (71%) and the most repeatable.** But it costs about 7× as much, and a run waiting for a human is lost if the server restarts. It is only a fit where neither of those matters.

The next step, as you planned, is a stronger model. The weakest point for every design is turning a human's hint into the right answer, so that's what a model test should measure first.

## Limits

- One model family (gpt-4o-mini), one domain, a 24-question held-out set: differences under about 5 points remain noise.
- The simulated human gives a perfect hint at once. Real requesters will be slower and vaguer.
- Tuning was done by one person on one tuning set. A second, independent tuning set would make the gains firmer.
- Latencies during tuning were measured with some steps running in parallel, so only the final held-out latencies are clean.
