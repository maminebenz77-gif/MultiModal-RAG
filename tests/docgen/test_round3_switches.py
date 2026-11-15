"""The round-3 switches reach the prompts they are meant to change, and a
run mixing two models is priced per model."""

from __future__ import annotations

from multimodal_rag import usage_meter
from multimodal_rag.docgen.agents.validator import validator_prompt
from multimodal_rag.docgen.agents.writers import escalation_prompt
from multimodal_rag.docgen.guidance import FOCUSED_ASK
from multimodal_rag.evaluation.agent_comparison.metrics import run_cost_usd


def test_the_validator_sees_the_persons_reply_only_when_given_one() -> None:
    with_hint = validator_prompt(
        "Does it pass?", "It fails Rev C.", [], hint="The current revision."
    )
    without = validator_prompt("Does it pass?", "It fails Rev C.", [])
    assert "WHAT THE PERSON ASKING SAID WHEN ASKED\nThe current revision." in with_hint
    assert "WHAT THE PERSON ASKING SAID" not in without


def test_a_focused_escalation_tells_the_writer_what_not_to_ask() -> None:
    assert FOCUSED_ASK in escalation_prompt("Is it OK for the trial?", [], focused=True)
    assert FOCUSED_ASK not in escalation_prompt("Is it OK for the trial?", [])


def test_a_mixed_model_run_is_priced_per_model() -> None:
    with usage_meter.measure() as usage:
        usage_meter.record(1_000_000, 0, model="gpt-4.1")
        usage_meter.record(1_000_000, 0, model="gpt-4o-mini")
    assert usage.by_model == {"gpt-4.1": [1_000_000, 0], "gpt-4o-mini": [1_000_000, 0]}
    record = {"input_tokens": 2_000_000, "output_tokens": 0, "tokens_by_model": usage.by_model}
    # $2.00 + $0.15 per million input tokens, at list price.
    assert round(run_cost_usd([record]), 2) == 2.15


def test_a_kept_draft_says_what_the_checker_doubted() -> None:
    from multimodal_rag.docgen.guidance import unverified

    text = unverified("It passes.", "The limit  is\nnot in the evidence.")
    assert text == (
        "It passes.\n\n(Not fully confirmed against the documents: "
        "The limit is not in the evidence.)"
    )


def test_out_of_retries_after_hint_needs_both_a_reply_and_a_spent_budget() -> None:
    from typing import Any

    from multimodal_rag.docgen.nodes.answering import out_of_retries_after_hint

    state: Any = {"configuration": {"max_retries": 3}}
    three: Any = [{}] * 3
    assert out_of_retries_after_hint(state, {"human_guidance": "Tank T-4."}, three)  # type: ignore[arg-type]
    assert not out_of_retries_after_hint(state, {"human_guidance": None}, three)  # type: ignore[arg-type]
    assert not out_of_retries_after_hint(state, {"human_guidance": "Tank T-4."}, three[:2])  # type: ignore[arg-type]


def test_harmonizing_never_drops_a_doubt_note() -> None:
    from multimodal_rag.docgen.guidance import keep_doubt_note, unverified

    before = unverified("It fails.", "The limit is not in the evidence.")
    restored = keep_doubt_note(before, "The batch fails.")
    assert restored == (
        "The batch fails.\n\n(Not fully confirmed against the documents: "
        "The limit is not in the evidence.)"
    )
    assert keep_doubt_note(before, before) == before  # kept by the rewrite: not doubled
    assert keep_doubt_note("It passes.", "The batch passes.") == "The batch passes."
