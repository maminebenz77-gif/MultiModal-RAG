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
