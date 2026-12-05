"""Design D is a copy of design B on another framework: these tests run both
through their REAL frameworks and the real OpenAI client, with only the HTTP
layer faked, and compare what each sends to OpenAI. Costs nothing."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from multimodal_rag import usage_meter
from multimodal_rag.docgen.agents import build_agents
from multimodal_rag.docgen.agents.deps import HumanReply
from multimodal_rag.docgen.enhancements import Enhancements
from multimodal_rag.docgen.openai_sdk import SdkAgents, run_openai_sdk_docgen
from multimodal_rag.docgen.pydantic_agent import build_orchestrator, run_pydantic_docgen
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
QUESTIONS: list[Any] = [
    {"id": "q1", "text": "Flash point?", "sources_required": ["task_docs"], "status": "pending"}
]
DRAFT = {"answer": "42.5", "status": "answered", "reasoning_summary": "s"}


def call(name: str, **args: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_" + uuid.uuid4().hex[:8],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


def text(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


class Human:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def ask(self, question_id: str, question: str, note: Any) -> HumanReply:
        self.asked.append(note["question_for_human"])
        return HumanReply("reformulate", "It is tank T-4.")


def _client(script: list[dict[str, Any]], sent: list[dict[str, Any]]) -> AsyncOpenAI:
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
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

    return AsyncOpenAI(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
    )


def run_b(script: list[dict[str, Any]], human: Any = None, tools: Any = None) -> tuple[Any, ...]:
    sent: list[dict[str, Any]] = []
    model = OpenAIChatModel("gpt-4.1", provider=OpenAIProvider(openai_client=_client(script, sent)))
    results = run_pydantic_docgen(
        build_agents(model),
        build_orchestrator(model),
        tools or make_tools()[0],
        [TASK, REF],
        QUESTIONS,
        human or Human(),
        enhancements=SWITCHES,
    )
    return results["q1"], sent


def run_d(script: list[dict[str, Any]], human: Any = None, tools: Any = None) -> tuple[Any, ...]:
    sent: list[dict[str, Any]] = []
    model = build_chat_model("openai/gpt-4.1", None, None, client=_client(script, sent))
    with usage_meter.measure() as usage:
        results = run_openai_sdk_docgen(
            SdkAgents(model),
            tools or make_tools()[0],
            [TASK, REF],
            QUESTIONS,
            human or Human(),
            enhancements=SWITCHES,
        )
    return results["q1"], sent, usage


def _scenario() -> list[dict[str, Any]]:
    """Search, a draft the checker rejects, a second draft it accepts."""
    return [
        call("answer_question", question_id="q1", related_context=""),
        call("search", query="flash point", source="task_docs", doc_ids=None),
        call("final_result", **DRAFT),
        call("final_result", valid=False, reason="No limit compared."),
        call("final_result", **DRAFT),
        call("final_result", valid=True, reason="ok"),
        text("All answered."),
        call("final_result", answers=[{"question_id": "q1", "text": "It is 42.5."}]),
    ]


def _comparable(request: dict[str, Any]) -> dict[str, Any]:
    """What the model is shown and told to do; call ids are random per run."""
    messages = []
    for m in request["messages"]:
        m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls")}
        if m.get("tool_calls"):
            m["tool_calls"] = [
                (tc["function"]["name"], json.loads(tc["function"]["arguments"]))
                for tc in m["tool_calls"]
            ]
        if m.get("content") is None:
            m.pop("content", None)
        messages.append(m)
    return {
        "messages": messages,
        "tools": [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description"),
                "parameters": t["function"]["parameters"],
                "strict": bool(t["function"].get("strict")),
            }
            for t in request.get("tools", [])
        ],
        "tool_choice": request.get("tool_choice"),
        "parallel_tool_calls": request.get("parallel_tool_calls"),
    }


def _with_the_person() -> list[dict[str, Any]]:
    """Three rejections, the forced ask, the reply, then an accepted draft."""
    script = [
        call("answer_question", question_id="q1", related_context=""),
        call("search", query="flash point", source="task_docs", doc_ids=None),
    ]
    for _ in range(3):
        script += [call("final_result", **DRAFT), call("final_result", valid=False, reason="No.")]
    return [
        *script,
        call(
            "ask_human",
            what_i_searched="a",
            what_i_found="b",
            why_not_enough="c",
            question_for_human="Which tank?",
        ),
        call("final_result", **DRAFT),
        call("final_result", valid=True, reason="ok"),
        text("All answered."),
        call("final_result", answers=[{"question_id": "q1", "text": "It is 42.5."}]),
    ]


@pytest.mark.parametrize("scenario", [_scenario, _with_the_person])
def test_d_shows_the_model_what_b_shows_it(scenario: Any) -> None:
    _, b_sent = run_b(scenario())
    _, d_sent, _ = run_d(scenario())

    assert len(d_sent) == len(b_sent) == len(scenario())
    for i, (b, d) in enumerate(zip(b_sent, d_sent, strict=True)):
        b_req, d_req = _comparable(b), _comparable(d)
        assert d_req["messages"] == b_req["messages"], f"request {i}: messages differ"
        assert d_req["tool_choice"] == b_req["tool_choice"], f"request {i}"
        assert d_req["parallel_tool_calls"] == b_req["parallel_tool_calls"], f"request {i}"
        b_tools = {t["name"]: t for t in b_req["tools"]}
        d_tools = {t["name"]: t for t in d_req["tools"]}
        assert list(d_tools) == list(b_tools), f"request {i}: tool list"
        for name, bt in b_tools.items():
            dt = d_tools[name]
            assert dt["description"] == bt["description"], f"request {i}, {name}: description"
            assert dt["strict"] == bt["strict"], f"request {i}, {name}: strict"
            assert _fields(dt["parameters"]) == _fields(bt["parameters"]), f"{i}, {name}: params"


def _fields(schema: dict[str, Any]) -> dict[str, Any]:
    """Parameter names, types, descriptions and which are required -- not the
    JSON-Schema spelling each library prefers ($ref vs inline, titles)."""
    defs = schema.get("$defs", {})

    def walk(s: dict[str, Any]) -> Any:
        if "$ref" in s:
            return walk(defs[s["$ref"].split("/")[-1]])
        if "anyOf" in s:
            return sorted((walk(x) for x in s["anyOf"]), key=str)
        out: dict[str, Any] = {"type": s.get("type"), "enum": s.get("enum")}
        if s.get("description"):
            out["description"] = re.sub(r"\s+", " ", s["description"])
        if "properties" in s:
            out["properties"] = {k: walk(v) for k, v in s["properties"].items()}
        if "items" in s:
            out["items"] = walk(s["items"])
        return out

    return {"fields": walk(schema), "required": sorted(schema.get("required", []))}


def test_rejections_force_the_human_then_keep_the_doubt() -> None:
    script = [
        call("answer_question", question_id="q1", related_context=""),
        call("search", query="flash point", source="task_docs", doc_ids=None),
    ]
    for _ in range(3):
        script += [call("final_result", **DRAFT), call("final_result", valid=False, reason="No.")]
    script += [
        call(
            "ask_human",
            what_i_searched="a",
            what_i_found="b",
            why_not_enough="c",
            question_for_human="Which tank?",
        )
    ]
    for _ in range(3):
        script += [call("final_result", **DRAFT), call("final_result", valid=False, reason="No.")]
    script += [
        text("Done."),
        call("final_result", answers=[{"question_id": "q1", "text": "It is 42.5."}]),
    ]
    human = Human()

    result, sent, usage = run_d(script, human)

    assert human.asked == ["Which tank?"]
    assert (result.status, result.validation_failures) == ("answered", 6)
    assert "Not fully confirmed" in result.text
    assert "call ask_human now" in json.dumps(sent) and "GUIDANCE FROM A HUMAN" in json.dumps(sent)
    assert usage.requests == len(sent) and not script


def test_a_question_rejected_eight_times_ends_without_an_answer() -> None:
    script = [
        call("answer_question", question_id="q1", related_context=""),
        call("search", query="x", source="task_docs", doc_ids=None),
    ]
    for _ in range(8):
        script += [
            call("final_result", **DRAFT),
            call("final_result", valid=False, reason="Wrong."),
        ]
    script += [text("Done.")]

    result, _, _ = run_d(script)

    assert (result.status, result.text) == ("skipped", None)
    assert "last rejection: Wrong." in result.error
    assert not script


def test_the_table_tool_receives_its_arguments() -> None:
    tools, _ = make_tools()
    tools._tables["doc-report"] = tables_from_markdown(
        ["| Tank | Water |\n| --- | --- |\n| T-1 | 12 |\n| T-4 | 44 |"]
    )
    script = [
        call("answer_question", question_id="q1", related_context=""),
        call(
            "query_table",
            doc_id="doc-report",
            filters=[{"column": "Water", "op": ">", "value": "30"}],
            sort_by=None,
            descending=False,
            limit=10,
        ),
        call("final_result", **DRAFT),
        call("final_result", valid=True, reason="ok"),
        text("Done."),
        call("final_result", answers=[{"question_id": "q1", "text": "T-4 reads 44."}]),
    ]
    _, sent, _ = run_d(script, tools=tools)

    [event] = tools.recorder.events
    assert (event.tool, event.result["matched"]) == ("query_table", 1)
    assert "| T-4 | 44 |" in json.dumps(sent[2]["messages"])


def _bad_then_good() -> list[dict[str, Any]]:
    return [
        call("answer_question", question_id="q1", related_context=""),
        call("search", query="x", doc_ids="not-a-list"),  # 'source' missing, wrong type
        call("search", query="x", source="task_docs", doc_ids=None),
        call("final_result", **DRAFT),
        call("final_result", valid=True, reason="ok"),
        text("Done."),
        call("final_result", answers=[{"question_id": "q1", "text": "42.5"}]),
    ]


def test_a_badly_formed_call_gets_bs_exact_error_message() -> None:
    """The SDK hides what was wrong; without it the model repeats the call."""
    b_result, b_sent = run_b(_bad_then_good())
    d_result, d_sent, _ = run_d(_bad_then_good())

    b_error, d_error = b_sent[2]["messages"][-1], d_sent[2]["messages"][-1]
    assert d_error["role"] == b_error["role"] == "tool"
    assert d_error["content"] == b_error["content"]
    assert "2 validation errors" in d_error["content"]
    assert b_result.status == d_result.status == "answered"


@pytest.mark.parametrize("runner", [run_b, run_d])
def test_only_failures_in_a_row_use_up_a_tools_retries(runner: Any) -> None:
    """Three bad calls in a row end the question; three with good calls in
    between do not."""
    good = call("search", query="x", source="task_docs", doc_ids=None)
    script = [call("answer_question", question_id="q1", related_context="")]
    for _ in range(3):
        script += [call("search", query="x"), good]
    script += [
        call("final_result", **DRAFT),
        call("final_result", valid=True, reason="ok"),
        text("Done."),
        call("final_result", answers=[{"question_id": "q1", "text": "42.5"}]),
    ]
    assert runner(script)[0].status == "answered" and not script

    script = [call("answer_question", question_id="q1", related_context="")]
    script += [call("search", query="x") for _ in range(3)] + [text("Done.")]
    assert runner(script)[0].status == "skipped" and not script
