"""The rule texts behind docgen's enhancements, shared by every design.

One copy, used by the LangGraph prompts (nodes/answering.py, validation.py)
and by the Pydantic AI agents' instructions (agents/), so a difference
between designs can never come from one of them getting better wording.

Deliberately domain-free: no fuel, oil, engines or any other field. Each
rule targets a failure measured in the agent comparison (see that report's
"How wrong can each design be"), stated for documents in general. What a
run is about comes from the user's own brief, rendered by brief_section().
"""

from __future__ import annotations

ANSWER_RULES = """## HOW TO ANSWER
- State exact values with their units, and name the document each one comes from.
- For a yes/no, pass/fail or acceptable/not question: for every requirement that applies, give \
the measured value, the limit, and the comparison ("3 against a maximum below 3: fails"). Respect \
whether a limit is strict or inclusive, convert units when the documents use different ones, \
and apply any condition attached to a limit (a limit that only applies in some cases, an \
alternative limit, a limit that depends on a category).
- General statements -- "produced under a quality system", "no incidents recorded", "tested to \
the specification", "released" -- are NOT evidence that a specific requirement is met.
- If a passage points somewhere else ("see the certificate", "see annex B", "listed in the \
register"), find and use that source before concluding.
- Only the current revision of a requirement applies; mention a superseded one only as \
superseded.
- If the documents hold several values that could answer the question (different conditions, \
methods, dates, locations or revisions), give each with what it refers to, and say which one a \
requirement uses.
- If the answer depends on a fact about the person asking that the documents cannot hold \
(which of their own assets, sites, agreements or options is meant), do not assume it: say what \
it depends on and answer for each case.
- Only if the information is genuinely absent after looking, say plainly that the documents do \
not contain it."""

STRICT_VALIDATOR_RULES = """Also INVALID if any of these is true:
- It gives a yes/no, pass/fail or acceptable/not conclusion without naming the value and the \
limit it compared, or the comparison itself is wrong (strict vs inclusive limit, units, a \
condition attached to the limit).
- Its conclusion rests only on general statements (quality systems, "no incidents", "tested", \
"released") instead of the specific requirement and the specific result.
- The EVIDENCE holds several values that could answer the QUESTION and the answer silently \
picks one without saying which one it chose and why.
- It assumes a fact about the person asking (which of their assets, sites, agreements or \
options) that the EVIDENCE does not state."""

CLARIFY_PROMPT = """## ROLE
You decide whether a QUESTION about a set of documents can be answered from documents alone.

## TASK
Some questions depend on a fact about the person asking that no document could hold: which of \
their own assets, sites, agreements, plans or options they mean -- typically phrased with \
"our", "my", "we", or a reference to something the person knows but has not described. If the \
answer would DIFFER depending on that unknown fact, the person must be asked first.
A question that only names things the documents themselves identify (a batch, a sample, a \
document, a requirement) does NOT need the person, even if it is hard.
{{brief}}
## QUESTION
{{question}}

## OUTPUT FORMAT
Exactly one JSON object, nothing else:
{"needs_requester_info": true|false, "missing_fact": "<what is unknown, or empty>", \
"question_for_human": "<one specific question to ask them, or empty>"}"""


HINT_FOR_VALIDATOR = """## WHAT THE PERSON ASKING SAID WHEN ASKED
{hint}
Their reply settles which case they mean, or where to look. Judge the ANSWER for that case: \
following the reply is not an unsupported claim, but every value the ANSWER states must still be \
supported by the EVIDENCE."""

FOCUSED_ASK = """Ask the person only for what they alone can know: which of their own assets, \
sites, agreements, plans or cases they mean, or what they intend. Never ask them for a value, a \
limit, a rule or what a document says: those belong to the documents, and finding them is the \
assistant's job. If the documents simply do not contain the answer, say that instead of asking."""


UNVERIFIED_NOTE = "(Not fully confirmed against the documents: {reason})"
_UNVERIFIED_START = UNVERIFIED_NOTE.split("{", 1)[0]


def unverified(answer: str, reason: str) -> str:
    """The last draft, kept after the person replied (answer_after_hint), with
    the checker's doubt stated so a reader knows what to verify."""
    reason = " ".join(reason.split())
    if len(reason) > 300:
        reason = reason[:299] + "…"
    return f"{answer.strip()}\n\n" + UNVERIFIED_NOTE.format(reason=reason)


def keep_doubt_note(before: str, after: str) -> str:
    """The tone harmonizer rewrites every answer and, in round 3c, silently
    dropped every doubt note -- turning a flagged answer into a confident one.
    Put the note back when a rewrite lost it."""
    start = before.find(_UNVERIFIED_START)
    if start == -1 or _UNVERIFIED_START in after:
        return after
    return f"{after.rstrip()}\n\n{before[start:]}"


def hint_section(hint: str | None) -> str:
    """What the person said when asked, for the validator (hint_to_validator)."""
    if not hint or not hint.strip():
        return ""
    return "\n" + HINT_FOR_VALIDATOR.format(hint=hint.strip()) + "\n"


def brief_section(brief: str) -> str:
    """The user's own description of what they are working on -- the only
    place a run's domain comes from."""
    if not brief.strip():
        return ""
    return f"\n## WHAT THE USER IS WORKING ON (their own words)\n{brief.strip()}\n"


GUIDED_PLAN = """The person's reply above changes what to look for. Use its specific names, \
identifiers and values as search terms and as table filters, and search for the requirements \
that apply to exactly the case it describes (a category, variant, site, agreement or test it \
names) -- not for the question's general wording again."""

GUIDED_ANSWER = """Apply the person's reply: re-check every requirement for exactly the case it \
describes, using the values that apply to that case. A general statement about the product is \
not a check."""
