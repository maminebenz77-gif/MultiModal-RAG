"""Design D end to end through the REAL OpenAI Agents SDK and OpenAI client,
with only the HTTP layer faked: every model reply is scripted, so this costs
nothing and still checks tool schemas, tool wiring, typed outputs, the
checker's retry loop, the human, and the cost meter."""

from __future__ import annotations

import json
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.test import TestModel

from multimodal_rag import usage_meter
from multimodal_rag.docgen.agents import build_agents
from multimodal_rag.docgen.agents.deps import HumanReply
from multimodal_rag.docgen.enhancements import Enhancements
from multimodal_rag.docgen.openai_sdk import TOOLS, SdkAgents, run_openai_sdk_docgen
from multimodal_rag.docgen.table_query import tables_from_markdown
from multimodal_rag.providers.openai_agents_model import build_chat_model
from tests.docgen.agents.fakes import REF, TASK, make_tools

SWITCHES = Enhancements.of(
    "strict_validator",
    "image_tool",
    "table_tool",
    "clarify_first",
    "hint_to_validator",
    "focused_escalation",
    "answer_after_hint",
)


def _call(name: str, **args: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def _json(**value: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": json.dumps(value)}


def _draft(text: str) -> dict[str, Any]:
    return _json(answer=text, status="answered", reasoning_summary="searched")


def _verdict(valid: bool, reason: str = "ok") -> dict[str, Any]:
    return _json(valid=valid, reason=reason)


def _agents(script: list[dict[str, Any]], seen: list[dict[str, Any]]) -> SdkAgents:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4.1",
                "choices": [{"index": 0, "finish_reason": "stop", "message": script.pop(0)}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    client = AsyncOpenAI(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
    )
    return SdkAgents(build_chat_model("openai/gpt-4.1", None, None, client=client))


class Human:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def ask(self, question_id: str, question: str, note: Any) -> HumanReply:
        self.asked.append(note["question_for_human"])
        return HumanReply("reformulate", "It is tank T-4.")


def _run(script: list[dict[str, Any]], human: Any = None, tools: Any = None) -> tuple[Any, ...]:
    seen: list[dict[str, Any]] = []
    tools = tools or make_tools()[0]
    questions: list[Any] = [
        {"id": "q1", "text": "Flash point?", "sources_required": ["task_docs"], "status": "pending"}
    ]
    with usage_meter.measure() as usage:
        results = run_openai_sdk_docgen(
            _agents(script, seen),
            tools,
            [TASK, REF],
            questions,
            human or Human(),
            enhancements=SWITCHES,
        )
    return results["q1"], seen, usage, tools


def test_the_tools_offered_are_the_pydantic_designs_own() -> None:
    """Same names, descriptions and parameters, or B against D would compare
    two different toolboxes."""
    b = build_agents(TestModel()).answerer._function_toolset.tools
    assert sorted(t.name for t in TOOLS) == sorted(b)
    for tool in TOOLS:
        theirs = b[tool.name].tool_def
        assert (
            tool.description.split()
            == (theirs.description or "").split()[: len(tool.description.split())]
        )
        assert set(tool.params_json_schema["properties"]) == set(
            theirs.parameters_json_schema["properties"]
        )


def test_a_search_then_an_accepted_answer_then_the_tone_pass() -> None:
    script = [
        _call("search", query="flash point", source="task_docs", doc_ids=None),
        _draft("Flash point 42.5 °C (report.pdf)."),
        _verdict(True),
        _json(answers=[{"question_id": "q1", "text": "The flash point is 42.5 °C."}]),
    ]
    result, seen, usage, tools = _run(script)

    assert (result.status, result.text) == ("answered", "The flash point is 42.5 °C.")
    assert [e.tool for e in tools.recorder.events] == ["search"]
    assert "42.5" in json.dumps(seen[1]["messages"], ensure_ascii=False)  # the tool's reply
    assert (usage.requests, usage.by_model["gpt-4.1"]) == (4, [40, 8])
    assert not script


def test_rejections_send_the_reason_back_then_force_the_human_and_keep_the_doubt() -> None:
    script = [_call("search", query="flash point", source="task_docs", doc_ids=None)]
    for _ in range(3):
        script += [_draft("42.5"), _verdict(False, "No limit compared.")]
    script += [
        _call(
            "ask_human",
            what_i_searched="a",
            what_i_found="b",
            why_not_enough="c",
            question_for_human="Which tank?",
        )
    ]
    for _ in range(3):
        script += [_draft("42.5"), _verdict(False, "Still no limit.")]
    script += [_json(answers=[{"question_id": "q1", "text": "It is 42.5."}])]
    human = Human()

    result, seen, _, _ = _run(script, human)

    assert human.asked == ["Which tank?"]
    assert (result.status, result.validation_failures) == ("answered", 6)
    assert "Not fully confirmed" in result.text
    sent = json.dumps(seen, ensure_ascii=False)
    assert "call ask_human now" in sent and "GUIDANCE FROM A HUMAN" in sent
    assert not script


def test_a_question_that_keeps_being_rejected_ends_without_an_answer() -> None:
    script = [_call("search", query="x", source="task_docs", doc_ids=None)]
    for _ in range(8):
        script += [_draft("42.5"), _verdict(False, "Wrong.")]

    result, _, _, _ = _run(script)

    assert (result.status, result.text) == ("skipped", None)
    assert "last rejection: Wrong." in result.error
    assert not script


def test_the_table_and_image_tools_receive_their_arguments() -> None:
    tools, _ = make_tools()
    tools._tables["doc-report"] = tables_from_markdown(
        ["| Tank | Water |\n| --- | --- |\n| T-1 | 12 |\n| T-4 | 44 |"]
    )
    script = [
        _call(
            "query_table",
            doc_id="doc-report",
            filters=[{"column": "Water", "op": ">", "value": "30"}],
            sort_by=None,
            descending=False,
            limit=10,
        ),
        _call("inspect_image", doc_id="doc-unknown", question="What does the stamp say?"),
        _draft("T-4 reads 44."),
        _verdict(True),
        _json(answers=[{"question_id": "q1", "text": "T-4 reads 44."}]),
    ]
    _, seen, _, _ = _run(script, tools=tools)

    [event] = tools.recorder.events  # an unknown doc_id is answered, not recorded
    assert (event.tool, event.result["matched"]) == ("query_table", 1)
    assert "| T-4 | 44 |" in json.dumps(seen[1]["messages"])
    assert "No document 'doc-unknown'" in seen[2]["messages"][-1]["content"]
    assert not script
