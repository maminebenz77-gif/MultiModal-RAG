"""The user's own description of each run -- what a person would type when
starting a docgen job. It is the ONLY place a run's domain enters: every
agent prompt and rule is domain-free (docgen/guidance.py).

Written as a requester would write it, and deliberately free of anything
that would give answers away: no engine variants, no limits, no hints about
where values are hidden.
"""

BRIEFS = {
    "fuel": (
        "I'm reviewing a supplier's dossier for one batch of aviation turbine fuel against our "
        "engine manufacturer's approved fuel specification and the documents that go with it "
        "(annexes, registers, summaries). The task documents are the supplier's dossier; the "
        "reference documents are the manufacturer's requirements. Please answer only from these "
        "documents, with exact values and units, and say which document each value comes from."
    ),
    "oil": (
        "I'm reviewing a supplier's dossier for one lot of turbine engine oil, including the "
        "in-service oil analysis results of the engines that use it, against our engine "
        "manufacturer's oil specification and the documents that go with it (approval lists, "
        "condition-monitoring limits, briefings). The task documents are the supplier's dossier; "
        "the reference documents are the manufacturer's requirements. Please answer only from "
        "these documents, with exact values and units, and say which document each value comes "
        "from."
    ),
}

DEV = [
    ("fuel", "dossier-1"),
    ("fuel", "dossier-2"),
    ("fuel", "dossier-3"),
    ("oil", "dossier-1"),
    ("oil", "dossier-2"),
    ("oil", "dossier-3"),
]
"""Tuning set: every enhancement is judged on these 36 questions only."""

HELD_OUT = [
    ("fuel", "dossier-4"),
    ("fuel", "dossier-5"),
    ("oil", "dossier-4"),
    ("oil", "dossier-5"),
]
"""Never looked at while tuning; the final comparison reports them separately."""
