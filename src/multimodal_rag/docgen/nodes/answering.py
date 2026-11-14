"""The per-question subgraph's remaining pieces: picking the next
question, formulating a search query, drafting an answer, routing
after validation, and accepting or escalating the result.

formulate_query runs before EVERY retrieval, not just retries -- a
question's own text can be a bad standalone search query (it can refer
back to an earlier question, "it"/"that"), and a retry that reused the
same query against the same corpus would deterministically get back
the exact same chunks every time, which can never fix a retrieval
problem no matter how many times the answer gets rewritten.

Functions here that only touch `state` (select_next_question,
accept_answer, escalate, the two routers, question_by_id,
prior_qa_pairs) are plain, graph-independent and directly testable.
formulate_query/generate_answer_text need an LLMProvider, injected the
same optional way as validate_answer, for the same testability reason.
The actual graph nodes that call formulate_query/retrieve_for_question/
generate_answer_text/validate_answer, with a bound Retriever and
LLMProvider and the try/except that turns a persistent failure into a
rejected attempt instead of crashing the whole run, are built as
closures in docgen/graph.py instead of living here, so this module
stays about WHAT each step does, not how its dependencies get wired in
or how a failure gets handled.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from ...providers.base import LLMProvider
from ...providers.factory import get_llm
from ...tracing import get_rendered_prompt, labelled_model_call
from ..enhancements import NONE, Enhancements
from ..guidance import ANSWER_RULES, GUIDED_ANSWER, GUIDED_PLAN, brief_section
from ..state import Attempt, DocGenState, InProgress, Question
from .retrieval import RetrievedChunk, format_chunks

DEFAULT_MAX_RETRIES = 3
"""Fallback used when constructing a fresh Configuration (state["configuration"]["max_retries"]
is the real, per-run value route_after_validation reads -- see docgen/graph.py). Distinct from
LangGraph's own per-node retry_policy (docgen/graph.py), which is for a genuinely transient
failure (a dropped connection), not a node succeeding and deliberately judging the result
invalid, or a persistent failure that already survived those automatic attempts."""

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_ANSWER_PROMPT_NAME = "docgen_answer_prompt"

# {{double-braced}} -- Langfuse's own templating syntax (see
# tracing.get_rendered_prompt), not Python's str.format().
_ANSWER_PROMPT = """## ROLE
You are a careful research assistant. Answer the QUESTION using only the CONTEXT given -- do \
not use outside knowledge, and do not guess at anything the CONTEXT doesn't support.
{{brief}}{{rules}}{{history}}
## QUESTION
{{question}}

## CONTEXT
{{context}}

## ANSWER
Write the answer directly, in plain prose. Do not repeat the question."""

_HISTORY_HEADER = """
## PREVIOUS ATTEMPTS (rejected -- do not repeat the same mistake)
{attempts}
"""

_QUERY_PROMPT_NAME = "docgen_query_prompt"

_QUERY_PROMPT = """## ROLE
You turn a QUESTION into a short, standalone search query for a document retrieval system.

## TASK
Resolve any pronouns or references in the QUESTION ("it", "that", "the above", ...) using the \
PRIOR QUESTIONS AND ANSWERS below, then write a short search query focused on the concrete \
terms someone would search a document store for. Output ONLY the search query text -- no \
quotes, no explanation, nothing else.
{{prior_qa}}{{history}}
## QUESTION
{{question}}

## SEARCH QUERY"""

_PRIOR_QA_SECTION = """
## PRIOR QUESTIONS AND ANSWERS (for resolving references like "it")
{pairs}
"""

_RETRY_SECTION = """
## PREVIOUS SEARCH ATTEMPTS FOR THIS QUESTION (rejected -- try something meaningfully different)
{attempts}
"""

_GUIDANCE_SECTION = """
## GUIDANCE FROM A HUMAN (follow this -- it was given specifically to help with this question)
{guidance}
"""


def question_by_id(questions: list[Question], question_id: str) -> Question:
    for question in questions:
        if question["id"] == question_id:
            return question
    raise KeyError(f"No question with id={question_id!r}")


def prior_qa_pairs(state: DocGenState) -> list[tuple[str, str]]:
    """Every already-accepted question/answer pair, in question order --
    context formulate_query needs to resolve a later question's
    reference back to an earlier one ("it", "that")."""
    return [
        (question["text"], state["answers"][question["id"]]["text"])
        for question in state["questions"]
        if question["id"] in state["answers"]
    ]


def _format_attempts(attempts: list[Attempt]) -> str:
    return "\n".join(
        f"- Searched {attempt['query']!r}, answered {attempt['answer']!r} -- rejected because: "
        f"{attempt['reason']}"
        for attempt in attempts
    )


def formulate_query(
    question: str,
    prior_qa: list[tuple[str, str]],
    attempts: list[Attempt] | None = None,
    human_guidance: str | None = None,
    llm: LLMProvider | None = None,
) -> str:
    """Turns a question into a search query -- run before EVERY
    retrieval, first attempt included, not just retries: a question's
    own text can be a bad standalone query the moment it refers back to
    an earlier one ("How does it compare to the standard?"), so prior
    Q&A context is needed even the first time, not only when retrying.
    On a retry, `attempts` is also shown, so the new query is actually
    steered away from what already failed, not a blind re-ask of the
    same text against the same corpus (which would just return the
    exact same chunks every time). `human_guidance` is set only after
    ask_human's "reformulate" action -- a human's own steering context,
    separate from (and shown ahead of) automated rejection history."""
    llm = llm or get_llm()
    prior_qa_section = (
        _PRIOR_QA_SECTION.format(pairs=_format_prior_qa(prior_qa)) if prior_qa else ""
    )
    guidance_section = _GUIDANCE_SECTION.format(guidance=human_guidance) if human_guidance else ""
    history_section = _RETRY_SECTION.format(attempts=_format_attempts(attempts)) if attempts else ""
    prompt = get_rendered_prompt(
        _QUERY_PROMPT_NAME,
        _QUERY_PROMPT,
        prior_qa=prior_qa_section,
        history=guidance_section + history_section,
        question=question,
    )
    with labelled_model_call("plan search"):
        query = llm.generate([{"role": "user", "content": prompt}]).strip()
    return query


_SEARCH_PLAN_PROMPT_NAME = "docgen_search_plan_prompt"

_SEARCH_PLAN_PROMPT = """## ROLE
You plan ONE search of a document retrieval system for a QUESTION.

## TASK
1. Resolve any pronouns or references in the QUESTION using the PRIOR QUESTIONS AND ANSWERS.
2. Write a short search query with the concrete terms someone would search for.
3. Using the CORPUS OUTLINE (each document's doc_id, name, type, sections and table columns), \
choose the doc_ids of the documents most likely to contain the answer, or an empty list to \
search everything. Narrow only when the outline makes the right documents clear.
{{brief}}{{prior_qa}}{{history}}
## CORPUS OUTLINE
{{outline}}

## QUESTION
{{question}}

## OUTPUT FORMAT
Respond with EXACTLY one JSON object, nothing else:
{"query": "<search query>", "doc_ids": ["<doc_id>", ...]}"""


_SEARCH_PLAN_V2_PROMPT_NAME = "docgen_search_plan_v2_prompt"

_SEARCH_PLAN_V2_PROMPT = """## ROLE
You plan how to find the evidence for a QUESTION in a set of documents.

## TASK
1. Resolve any pronouns or references in the QUESTION using the PRIOR QUESTIONS AND ANSWERS.
2. Plan up to {{max_searches}} searches. Each has short, concrete search terms and, optionally, \
the doc_ids (from the CORPUS OUTLINE) to search inside. Use separate searches for separate parts \
of the question -- for example the measured result and the requirement it must meet -- and \
search each document type where the value could be: a report, a scanned certificate, a \
spreadsheet, a declaration, a reference document.{{tool_tasks}}
{{brief}}{{prior_qa}}{{history}}
## CORPUS OUTLINE
{{outline}}

## QUESTION
{{question}}

## OUTPUT FORMAT
Respond with EXACTLY one JSON object, nothing else:
{{output_format}}"""

_TABLE_TASK = """
3. If the answer needs specific rows of a spreadsheet (rows matching a value, the highest, \
lowest or latest), add a table query: the spreadsheet's doc_id, filters on its columns (op is \
one of =, !=, contains, >, >=, <, <=), an optional column to sort by, and how many rows. A filter \
value must be a real cell value (an identifier or number from the question or the documents), \
never a placeholder; to find rows someone flagged, use "contains" on a free-text column; to find \
the latest or highest, filter to the entity and sort descending."""

_IMAGE_TASK = """
4. If the answer may be printed inside an image (a scan, a photographed table, a chart), add an \
image question: the doc_id of the document holding the image and the exact question to ask \
about it."""


@dataclass(frozen=True)
class TableQuerySpec:
    doc_id: str
    filters: list[dict[str, str]]
    sort_by: str | None = None
    descending: bool = False
    limit: int = 10


@dataclass(frozen=True)
class SearchPlan:
    query: str
    doc_ids: list[str] | None
    searches: list[tuple[str, list[str] | None]] = field(default_factory=list)
    """Every planned search (the first is `query`/`doc_ids`)."""
    tables: list[TableQuerySpec] = field(default_factory=list)
    images: list[tuple[str, str]] = field(default_factory=list)
    """(doc_id, question) pairs for inspect_image."""

    def all_searches(self) -> list[tuple[str, list[str] | None]]:
        return self.searches or [(self.query, self.doc_ids)]


def _parse_search_plan(raw: str) -> SearchPlan:
    """Fail-soft: a reply that isn't the JSON asked for is used whole as the
    query, unscoped -- the same thing the plain formulate_query would have
    produced, so a formatting slip costs scoping, never the search."""
    match = _JSON_OBJECT_RE.search(raw)
    if match:
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("query"), str):
            ids = parsed.get("doc_ids")
            doc_ids = [str(i) for i in ids] if isinstance(ids, list) and ids else None
            return SearchPlan(parsed["query"].strip(), doc_ids)
    return SearchPlan(raw.strip(), None)


def _ids(value: Any) -> list[str] | None:
    return [str(i) for i in value] if isinstance(value, list) and value else None


def _parse_search_plan_v2(raw: str, max_searches: int) -> SearchPlan:
    match = _JSON_OBJECT_RE.search(raw)
    parsed: Any = None
    if match:
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            parsed = None
    if not isinstance(parsed, dict):
        return SearchPlan(raw.strip(), None)
    searches = [
        (str(item["query"]).strip(), _ids(item.get("doc_ids")))
        for item in parsed.get("searches", [])
        if isinstance(item, dict) and item.get("query")
    ][:max_searches]
    tables = []
    for item in parsed.get("table_queries", []) or []:
        if isinstance(item, dict) and item.get("doc_id"):
            filters = [
                f
                for f in item.get("filters", []) or []
                if isinstance(f, dict) and {"column", "op", "value"} <= set(f)
            ]
            tables.append(
                TableQuerySpec(
                    str(item["doc_id"]),
                    [{k: str(f[k]) for k in ("column", "op", "value")} for f in filters],
                    item.get("sort_by") or None,
                    bool(item.get("descending", False)),
                    int(item.get("limit", 10) or 10),
                )
            )
    images = [
        (str(item["doc_id"]), str(item.get("question", "")))
        for item in parsed.get("image_questions", []) or []
        if isinstance(item, dict) and item.get("doc_id")
    ]
    if not searches:
        return SearchPlan(raw.strip(), None, [], tables, images)
    return SearchPlan(searches[0][0], searches[0][1], searches, tables, images)


def formulate_search(
    question: str,
    prior_qa: list[tuple[str, str]],
    attempts: list[Attempt] | None,
    human_guidance: str | None,
    outline: str | None,
    llm: LLMProvider | None = None,
    brief: str = "",
    enhancements: Enhancements = NONE,
) -> SearchPlan:
    """formulate_query plus document scoping: with a corpus outline, the
    model also picks which documents to search (inspect_corpus's fixed-step
    equivalent for this graph -- the outline is always given, rather than
    the model choosing whether to look). Without an outline it is exactly
    formulate_query."""
    if not outline:
        return SearchPlan(formulate_query(question, prior_qa, attempts, human_guidance, llm), None)
    llm = llm or get_llm()
    prior_qa_section = (
        _PRIOR_QA_SECTION.format(pairs=_format_prior_qa(prior_qa)) if prior_qa else ""
    )
    guidance_section = _GUIDANCE_SECTION.format(guidance=human_guidance) if human_guidance else ""
    if human_guidance and enhancements.guided_search:
        guidance_section += GUIDED_PLAN + "\n"
    history_section = _RETRY_SECTION.format(attempts=_format_attempts(attempts)) if attempts else ""
    e = enhancements
    if e.multi_search or e.table_tool or e.image_tool:
        max_searches = 3 if e.multi_search else 1
        output = '{"searches": [{"query": "<terms>", "doc_ids": ["<doc_id>", ...]}]'
        if e.table_tool:
            output += (
                ', "table_queries": [{"doc_id": "<id>", "filters": [{"column": "<name>", '
                '"op": "=", "value": "<v>"}], "sort_by": "<column or null>", '
                '"descending": true, "limit": 10}]'
            )
        if e.image_tool:
            output += ', "image_questions": [{"doc_id": "<id>", "question": "<question>"}]'
        output += "}  (use [] for any list you do not need)"
        prompt = get_rendered_prompt(
            _SEARCH_PLAN_V2_PROMPT_NAME,
            _SEARCH_PLAN_V2_PROMPT,
            max_searches=str(max_searches),
            tool_tasks=(_TABLE_TASK if e.table_tool else "")
            + (_IMAGE_TASK if e.image_tool else ""),
            brief=brief_section(brief),
            prior_qa=prior_qa_section,
            history=guidance_section + history_section,
            outline=outline,
            question=question,
            output_format=output,
        )
        with labelled_model_call("plan searches"):
            raw = llm.generate([{"role": "user", "content": prompt}])
        return _parse_search_plan_v2(raw, max_searches)
    prompt = get_rendered_prompt(
        _SEARCH_PLAN_PROMPT_NAME,
        _SEARCH_PLAN_PROMPT,
        brief=brief_section(brief),
        prior_qa=prior_qa_section,
        history=guidance_section + history_section,
        outline=outline,
        question=question,
    )
    with labelled_model_call("plan searches"):
        raw = llm.generate([{"role": "user", "content": prompt}])
    return _parse_search_plan(raw)


def _format_prior_qa(prior_qa: list[tuple[str, str]]) -> str:
    return "\n".join(f"- Q: {question}\n  A: {answer}" for question, answer in prior_qa)


def generate_answer_text(
    question: str,
    chunks: list[RetrievedChunk],
    attempts: list[Attempt] | None = None,
    human_guidance: str | None = None,
    llm: LLMProvider | None = None,
    brief: str = "",
    rules: bool = False,
    guided: bool = False,
) -> str:
    """Drafts an answer from the retrieved chunks. Shows prior REJECTED
    attempts (query/answer/reason) when retrying, so the model doesn't
    just repeat the same search and the same wrong answer, plus a
    human's own guidance (set only after ask_human's "reformulate"
    action), shown ahead of that automated history."""
    llm = llm or get_llm()
    guidance_section = _GUIDANCE_SECTION.format(guidance=human_guidance) if human_guidance else ""
    if human_guidance and guided:
        guidance_section += GUIDED_ANSWER + "\n"
    history_section = (
        _HISTORY_HEADER.format(attempts=_format_attempts(attempts)) if attempts else ""
    )
    prompt = get_rendered_prompt(
        _ANSWER_PROMPT_NAME,
        _ANSWER_PROMPT,
        brief=brief_section(brief),
        rules=("\n" + ANSWER_RULES + "\n") if rules else "",
        history=guidance_section + history_section,
        question=question,
        context=format_chunks(chunks),
    )
    with labelled_model_call("write answer"):
        answer = llm.generate([{"role": "user", "content": prompt}])
    return answer


def select_next_question(state: DocGenState) -> dict[str, Any]:
    """Picks the first still-pending question and opens a fresh
    InProgress record for it. Returns `{"current": None}` when none are
    left -- route_after_select is what actually decides where that
    sends the graph.

    A question a human just flagged in review (nodes/review.py's
    human_review) comes back through here exactly like any other
    pending question -- the only difference is its InProgress starts
    with the human's edit guidance already set, the same field
    escalation's own reformulate action already uses for the same
    purpose."""
    for question in state["questions"]:
        if question["status"] == "pending":
            guidance = (
                state["review"]["guidance"]
                if question["id"] in state["review"]["flagged_question_ids"]
                else None
            )
            return {
                "current": {
                    "question_id": question["id"],
                    "query": "",
                    "chunks": [],
                    "answer": "",
                    "attempts": [],
                    "valid": None,
                    "human_guidance": guidance,
                }
            }
    return {"current": None}


def route_after_select(state: DocGenState) -> Literal["attempt", "end"]:
    return "attempt" if state["current"] is not None else "end"


def route_after_validation(state: DocGenState) -> Literal["select_next", "retry", "escalate"]:
    """validate_answer (docgen/graph.py's validate_node) already calls
    record_answer directly on a valid verdict -- there's no separate
    "accept" node or route needed, same reasoning as route_after_human:
    `current` being cleared to None already says "this one is done,"
    without a dedicated flag. `max_retries` is per-run configuration
    (DEFAULT_MAX_RETRIES is only ever the fallback used when nothing
    else set it -- see Configuration), not a fixed constant, so a
    simple question can get fewer automatic retries before escalating
    and a complex one can get more."""
    current = state["current"]
    if current is None:
        return "select_next"
    max_retries = state["configuration"]["max_retries"]
    return "retry" if len(current["attempts"]) < max_retries else "escalate"


def out_of_retries_after_hint(
    state: DocGenState, current: InProgress, attempts: list[Attempt]
) -> bool:
    """The person has already replied and the fresh retries that reply bought
    are used up -- escalating again would only end in "no answer"
    (Enhancements.answer_after_hint keeps the last draft instead)."""
    max_retries = state["configuration"]["max_retries"]
    return bool(current["human_guidance"]) and len(attempts) >= max_retries


def route_after_human(state: DocGenState) -> Literal["retry", "select_next"]:
    """ask_human leaves `current` populated (non-None) only for its
    "reformulate" action -- "answer" and "skip" both clear it via
    record_answer/escalate()'s own return, same as a normal acceptance.
    No separate action flag needed: current's presence already says
    which happened."""
    return "retry" if state["current"] is not None else "select_next"


def record_answer(
    state: DocGenState,
    current: InProgress,
    text: str,
    accepted_by: Literal["validation", "human", "unverified"],
) -> dict[str, Any]:
    """Writes the final Answer and marks the question done -- shared by
    docgen/graph.py's validate_node (on a valid verdict) and
    nodes/escalation.py's ask_human (a human-provided one), so there is
    one place that does this instead of two near-identical copies.
    Deliberately not its own graph node: unlike ask_human (which MUST
    be separate from escalate() -- see escalate()'s own docstring --
    because interrupt() raises instead of returning), validate_node
    always returns normally, so there's no structural reason it
    couldn't call this directly on the "valid" branch."""
    answers = dict(state["answers"])
    answers[current["question_id"]] = {
        "text": text,
        "attempts": current["attempts"],
        "accepted_by": accepted_by,
    }
    questions = [
        {**q, "status": "answered"} if q["id"] == current["question_id"] else q
        for q in state["questions"]
    ]
    return {"answers": answers, "questions": questions, "current": None}


def escalate(state: DocGenState) -> dict[str, Any]:
    """Stand-in for nodes/escalation.py's real, interrupt-based
    ask_human (a later phase) -- for now, just marks the question
    escalated and stops, so this subgraph is fully testable before that
    human-in-the-loop machinery exists.

    Deliberately does NOT clear `current`: the spec calls for surfacing
    "the question, the retrieved chunks, and the last failed attempt"
    to a human, which means ask_human needs current.chunks/attempts
    still sitting in state when it eventually reads them -- clearing it
    here would discard exactly the information escalation exists to
    show someone."""
    current = state["current"]
    assert current is not None
    questions = [
        {**q, "status": "escalated"} if q["id"] == current["question_id"] else q
        for q in state["questions"]
    ]
    return {"questions": questions}
