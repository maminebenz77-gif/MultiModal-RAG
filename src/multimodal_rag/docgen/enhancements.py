"""Named switches for every docgen answering enhancement.

Each enhancement is a switch rather than an edit to the baseline, for one
reason: the agent-comparison tuning (evaluation/agent_comparison/tune.py)
must be able to turn each one on and off, measure it, and keep or drop it --
and record that history. A baseline that only existed as an older commit
could not be re-measured next to its successors.

Everything defaults to off, so production behaviour only changes when a
configuration is chosen on purpose.

Every prompt these switches add is written for documents in general --
"a requirement", "a measured value", "a document" -- never for one domain.
What makes a run about fuel, oil or anything else is the user's own brief
(DocGenState.request.text), passed through to every prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class Enhancements:
    answer_rules: bool = False
    """Answer/agent instructions v2: exact values + units + source, decisions
    spelled out as value vs limit, all readings for an ambiguous question,
    general statements are not evidence, follow pointers to other documents."""

    strict_validator: bool = False
    """Validator v2: also rejects unjustified pass/fail conclusions, answers
    resting on general statements, silent choice of one reading, and
    assumed facts about the requester."""

    multi_search: bool = False
    """Graph designs: the search plan may contain up to three searches, each
    with its own document filter, instead of one."""

    doubt_not_found: bool = False
    """Graph designs: a first-attempt "not in the documents" answer is sent
    back for one more, differently planned search before it is accepted."""

    image_tool: bool = False
    """inspect_image: re-read an image in a document with a specific question,
    through the vision model."""

    table_tool: bool = False
    """query_table: filter and sort a spreadsheet's rows by column, instead of
    hoping similarity search returns the right 30-row batch."""

    explore_retries: bool = False
    """Graph designs: with a deterministic first attempt (LLM_TEMPERATURE=0), re-plan a
    rejected attempt at temperature 0.7 -- at temperature 0 the planner re-issues the
    identical failing search plan, so retries stop being retries."""

    guided_search: bool = False
    """After a human replies, the planner must turn the reply's specific names,
    identifiers and values into search terms and table filters, and the draft
    must re-check every requirement for exactly that case -- the hint arrived in
    every run, but answers kept treating it as a label instead of a search."""

    clarify_first: bool = False
    """Before answering, decide whether the question depends on a fact about
    the requester that no document can hold; if so, ask at once."""

    hint_to_validator: bool = False
    """The validator also sees what the person said when asked. Without it, an
    answer that correctly applies the person's reply ("use the current
    revision") can be rejected as unsupported, and after the second rejection
    the question ends with no answer at all -- the largest single loss of the
    agent designs in round 2."""

    focused_escalation: bool = False
    """Questions to the person ask only what they alone can know (which of
    their own assets, sites, agreements or cases), never a value or rule the
    documents might hold -- round-2 escalations often asked for the limit."""

    answer_after_hint: bool = False
    """Once the person has replied, a question never ends with no answer: if the
    checker still rejects the answer after the fresh retries, the last draft is
    kept, marked as not fully confirmed with the checker's reason. Without it,
    the agent asks again, a person who already said all they know has nothing
    to add, and the question is dropped -- most of the "no answer" losses."""

    def on(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name)]

    def with_(self, *names: str) -> Enhancements:
        return replace(self, **{n: True for n in names})

    @classmethod
    def of(cls, *names: str) -> Enhancements:
        return cls().with_(*names)


NONE = Enhancements()
