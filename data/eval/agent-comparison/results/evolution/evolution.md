# Tuning evolution (tuning set: 6 dossiers, 36 questions)


## A · LangGraph

![evolution](evolution_langgraph.png)

| Step | Switches | Correct | Conf. wrong | Wrong decisions | Asked when needed | $/1,000 q | Decision | Why |
|---|---|---|---|---|---|---|---|---|
| 0-first-round | — | 48% | 10% | 53% | 11% | $1.12 | — | First full run (no brief, no enhancements), tuning-set questions only, 3 repeats. |
| A1-brief | — | 57% | 14% | 25% | 0% | $1.04 | kept | +6 points; the user's brief is now always on (it is how a run gets its domain). |
| A2-multi-search | multi_search | 61% | 14% | 50% | 17% | $1.43 | kept | +7 points, confidently wrong 19% -> 11%: finding more evidence was A's bottleneck. |
| A3-answer-rules | answer_rules, multi_search | 58% | 28% | 50% | 0% | $1.41 | dropped | -6 points, confidently wrong 11% -> 31%: forcing explicit value-vs-limit reasoning made the small model assertive on wrong comparisons (a change compared to a new-oil limit; a primary criterion applied despite the quoted alternative). |
| A4-doubt-not-found | multi_search, doubt_not_found | 62% | 19% | 50% | 0% | $1.18 | dropped | +1 point (noise); missed-evidence 7 -> 2 as intended, but the second search turned safe 'not found' answers into wrong values (confidently wrong 11% -> 22%) and made one truly absent fact hallucinated. Retest only with the strict validator. |
| A5-table-image-tools | multi_search, image_tool, table_tool | 64% | 14% | 38% | 0% | $1.22 | kept | +3 points; image questions 4/5 -> 5/5 via inspect_image; no added risk. Spreadsheet questions still 0/3: the planner's filters don't match real cell values. |
| A6-table-feedback | multi_search, image_tool, table_tool | 58% | 17% | 62% | 0% | $1.01 | kept | -4 points overall (noise band) but the targeted fix worked: the planner corrected its filter and solved a log question 0 -> 1. Side effect found: zero-match explanations landed in the draft's evidence on non-spreadsheet questions -> they now go only to the retry planner. |
| A7-strict-validator | strict_validator, multi_search, image_tool, table_tool | 56% | 17% | 62% | 0% | $1.02 | kept | Flat overall (-1), but wrong decisions 62% -> 25% and ambiguous questions 20% -> 53%: it rejects unjustified verdicts and silent one-reading answers. Needs-human escalations still 0. |
| A8-temperature-0 | strict_validator, multi_search, image_tool, table_tool · T=0 | 45% | 24% | 62% | 0% | $1.16 | dropped | Runs became repeatable (1/36 questions differ between repeats) but -12 points: at temperature 0 the planner re-issues the same failing plan (exact repeated searches 9% -> 17%), so the retry loop stops exploring. The judge's own temperature moved scores by <=3 points (re-scored). |
| A9-explore-retries | strict_validator, multi_search, doubt_not_found, image_tool, table_tool, explore_retries · T=0 | 58% | 17% | 50% | 8% | $1.63 | kept | Back to A7's level (0.58 over 2 repeats; was 0.45 at plain temperature 0) while staying repeatable (3/36 questions differ between repeats). Cost +60% and 30 s/question from the exploratory retries. |
| A10-clarify-first | strict_validator, multi_search, doubt_not_found, image_tool, table_tool, explore_retries, clarify_first · T=0 | 60% | 14% | 23% | 100% | $1.64 | kept | Asked the human on 12/12 needs-human questions (was 8%), 2 false alarms in 72 answers; right decisions 50% -> 77%, confidently wrong 17% -> 14%; +2 points overall. But after the hint needs-human answers are still right only 23% of the time. |
| A11-guided-search | strict_validator, multi_search, doubt_not_found, image_tool, table_tool, explore_retries, guided_search, clarify_first · T=0 | 57% | 15% | 36% | 100% | $1.91 | dropped | -3 points; needs-human answers only 23% -> 27% after the hint, cost +16%. Ran while the store was overloaded by a parallel run, so complex questions may be under-scored -- but no sign of the gain it targeted. |
| 0-first-round-held-out | — | 52% | 11% | 32% | 25% | $1.07 | — | First full run (no brief, no enhancements), tuning-set questions only, 3 repeats. |

## B · Pydantic AI

![evolution](evolution_pydantic.png)

| Step | Switches | Correct | Conf. wrong | Wrong decisions | Asked when needed | $/1,000 q | Decision | Why |
|---|---|---|---|---|---|---|---|---|
| 0-first-round | — | 67% | 17% | 33% | 44% | $5.43 | — | First full run (no brief, no enhancements), tuning-set questions only, 3 repeats. |
| B1-brief-neutral | — | 68% | 22% | 57% | 33% | $11.59 | kept | +2 points with field-neutral instructions and the user's brief (an earlier -8 reading was a store crash, re-run). Cost about 2x round 1: without field hints it inspects the corpus on nearly every question and runs ~9 searches. |
| B2-tools-strict | strict_validator, image_tool, table_tool | 65% | 11% | 17% | 67% | $13.10 | kept | -3 points (noise) but confidently wrong 22% -> 11%, wrong decisions 57% -> 17%, ambiguous 42% -> 58% -- the same risk reduction the strict validator gave the graph. |
| B3-clarify-first | strict_validator, image_tool, table_tool, clarify_first | 68% | 8% | 0% | 67% | $11.80 | kept | +2 points; confidently wrong 11% -> 8% (lowest of any step); no wrong decision given. It did not raise how often B asks (67%), and needs-human answers stay at 17% right. |
| B4-temperature-0 | strict_validator, image_tool, table_tool, clarify_first · T=0 | 64% | 10% | 30% | 33% | $19.91 | dropped | -4 points and cost +70% (.9 per 1,000 q): at temperature 0 the agent loops on query_table (6.6 calls/question) and more questions end unanswered after exhausting retries. Barely more repeatable (6/36 questions differ between repeats vs A9's 3/36). |
| 0-first-round-held-out | — | 66% | 29% | 42% | 33% | $2.66 | — | First full run (no brief, no enhancements), tuning-set questions only, 3 repeats. |

## C · Hybrid

![evolution](evolution_hybrid.png)

| Step | Switches | Correct | Conf. wrong | Wrong decisions | Asked when needed | $/1,000 q | Decision | Why |
|---|---|---|---|---|---|---|---|---|
| 0-first-round | — | 65% | 21% | 52% | 17% | $4.11 | — | First full run (no brief, no enhancements), tuning-set questions only, 3 repeats. |
| C1-brief-neutral | — | 64% | 17% | 43% | 17% | $7.84 | kept | Flat (-1) with field-neutral instructions and the brief; cost ~2x round 1 from extra exploration (1.2 inspect_corpus + 11.8 searches per question), as for B. |
| C2-tools-strict | strict_validator, image_tool, table_tool | 65% | 8% | 25% | 83% | $9.84 | kept | +1 point; confidently wrong 17% -> 8%, right decisions 43% -> 75%. The strict validator now rejects assumed answers so needs-human questions reach the human (83%) -- but only after 3 rejections, and all of them then ended unanswered. |
| C3-clarify-doubt | strict_validator, doubt_not_found, image_tool, table_tool, clarify_first | 63% | 8% | 20% | 100% | $6.39 | dropped | -2 points. Needs-human handled best yet (asked 100%, 45% right after the hint) but the clarifier agent over-fired: 17 needless ask-first interruptions in 36 questions ('which document are you referring to?') vs 2 in 72 for the graph's clarify step with the same rule text. |
| C3b-clarify-fixed | strict_validator, image_tool, table_tool, clarify_first | 67% | 8% | 20% | 100% | $7.06 | kept | +2 points (C's best); false ask-first alarms 17 -> 1 after one sentence in the typed field ('not knowing which document/value/requirement is never a reason'); still asks on every needs-human question; confidently wrong 8%; cost down to $7.06. |
| 0-first-round-held-out | — | 66% | 22% | 48% | 33% | $2.89 | — | First full run (no brief, no enhancements), tuning-set questions only, 3 repeats. |
| C4-temp0-explore | strict_validator, doubt_not_found, image_tool, table_tool, explore_retries, clarify_first · T=0 | 63% | 3% | 0% | 100% | $14.08 | dropped | -4 points at twice the cost ($14.08 per 1,000 q). Confidently wrong fell to 2.8% (lowest of any step) largely by answering less: 9 questions ended unanswered. A safer-but-slower option, not the default. |
