"""The LangGraph design's enhancement switches, driven end to end through the
real graph with a scripted LLM (same pattern as test_graph.py)."""

import json
import shutil
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from multimodal_rag.docgen.enhancements import Enhancements
from multimodal_rag.docgen.graph import build_graph, says_not_found
from multimodal_rag.docgen.ingest import ingest_folder
from multimodal_rag.docgen.nodes.answering import _parse_search_plan_v2
from multimodal_rag.docgen.sources import SourceSpec
from multimodal_rag.docgen.stack import DocgenStack
from multimodal_rag.docgen.state import DocGenState

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"


class _ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self._replies = iter(replies)
        self.prompts: list[str] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.prompts.append(messages[-1]["content"])
        try:
            return next(self._replies)
        except StopIteration:
            raise AssertionError("LLM was called more times than the test scripted") from None


def _source(stack: DocgenStack, tmp_path: Path) -> SourceSpec:
    folder = tmp_path / "task"
    folder.mkdir()
    shutil.copy(SAMPLES_DIR / "sample.md", folder / "sample.md")
    ingest_folder(folder, "docgen:task:enh", "public", stack)
    return SourceSpec(role="task_docs", tag="docgen:task:enh", required=True)


def _state(source: SourceSpec, question: str) -> DocGenState:
    return {
        "sources": [source],
        "questions": [{"id": "q1", "text": question, "sources_required": ["task_docs"],
                       "status": "pending"}],
        "answers": {}, "current": None, "output_path": None,
        "configuration": {"template": "", "format": "docx", "confirmed": True, "max_retries": 3},
        "review": {"decision": "pending", "flagged_question_ids": [], "guidance": None},
        "usage": {"llm_calls": 0},
        "request": {"text": "I review benchmark reports.", "corrections": []},
    }


def test_clarify_first_asks_the_human_before_any_search(stack: DocgenStack, tmp_path: Path) -> None:
    llm = _ScriptedLLM([json.dumps({"needs_requester_info": True, "missing_fact": "which API",
                                    "question_for_human": "Which deployment is yours?"})])
    graph = build_graph(stack, llm=llm, checkpointer=InMemorySaver(),
                        enhancements=Enhancements.of("clarify_first"))

    paused = graph.invoke(_state(_source(stack, tmp_path), "What latency does our API have?"),
                          {"configurable": {"thread_id": "t"}})

    payload = paused["__interrupt__"][0].value
    assert payload["kind"] == "ask_human"
    assert payload["message"]["question_for_human"] == "Which deployment is yours?"
    assert payload["attempts"] == []  # asked before searching, not after three failures
    assert "I review benchmark reports." in llm.prompts[0]  # the user's brief reaches the prompt


def test_doubt_not_found_sends_a_first_not_found_answer_back_without_a_model_call(
    stack: DocgenStack, tmp_path: Path
) -> None:
    llm = _ScriptedLLM([
        '{"query": "latency", "doc_ids": []}', "The context does not provide the latency.",
        '{"query": "hosted api latency table", "doc_ids": []}', "120ms on average.",
        '{"valid": true, "reason": "grounded"}',
        '{"q1": "120ms on average."}',  # harmonize
    ])
    graph = build_graph(stack, llm=llm, enhancements=Enhancements.of("doubt_not_found"))

    result = graph.invoke(_state(_source(stack, tmp_path), "What was the hosted API's latency?"))

    assert result["answers"]["q1"]["text"] == "120ms on average."
    [first] = result["answers"]["q1"]["attempts"]
    assert first["answer"].startswith("The context does not provide")
    assert "single search plan" in first["reason"]


def test_v2_plan_parser_keeps_up_to_the_allowed_searches_and_tool_requests() -> None:
    raw = json.dumps({
        "searches": [{"query": "a", "doc_ids": ["d1"]}, {"query": "b"}, {"query": "c"},
                     {"query": "d"}],
        "table_queries": [{"doc_id": "x", "filters": [{"column": "ESN", "op": "=", "value": "1"}],
                           "sort_by": "Hours", "descending": True, "limit": 3}],
        "image_questions": [{"doc_id": "img", "question": "what value?"}],
    })

    plan = _parse_search_plan_v2(raw, max_searches=3)

    assert plan.all_searches() == [("a", ["d1"]), ("b", None), ("c", None)]
    assert plan.tables[0].sort_by == "Hours" and plan.tables[0].filters[0]["column"] == "ESN"
    assert plan.images == [("img", "what value?")]


def test_not_found_detection() -> None:
    assert says_not_found("The documents do not contain a lubricity result.")
    assert not says_not_found("Lubricity was 0.52 mm.")
