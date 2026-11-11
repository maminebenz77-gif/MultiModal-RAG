"""In-memory stand-ins for the search backend, plus a scripted Pydantic AI
model that plays every docgen agent.

The scripted model is Pydantic AI's FunctionModel: instead of calling an API,
each model request calls a Python function with the conversation so far and
an AgentInfo (which tools and which output schema this agent has). One
function can therefore play the answerer, the validator, the escalation
writer, the harmonizer and the orchestrator -- it tells them apart by their
output schema -- which is what lets these tests run the REAL agents, tools,
validators and graphs with no network at all.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from multimodal_rag.docgen.sources import SourceSpec
from multimodal_rag.docgen.tools import DocgenTools, ToolRecorder
from multimodal_rag.stores.schema import SearchResult

TASK = SourceSpec(role="task_docs", tag="t:task", required=True)
REF = SourceSpec(role="reference_kb", tag="t:ref", required=False)


def result(chunk_id: str, doc_id: str, text: str, source: str = "report.pdf") -> SearchResult:
    return SearchResult(chunk_id=chunk_id, score=1.0, text=text, source=source, doc_id=doc_id,
                        element_types=["paragraph"], pages=[3])


class FakeRetriever:
    """Returns every chunk of the searched tag, narrowed to doc_ids -- enough
    to check that the doc_ids a tool applied are the ones that reach it."""

    def __init__(self, by_tag: dict[str, list[SearchResult]]) -> None:
        self.by_tag = by_tag
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        tag = kwargs["search_filter"].any_of["tags"][0]
        doc_ids = kwargs.get("doc_ids")
        self.calls.append({"query": query, "tag": tag, "doc_ids": doc_ids})
        return [r for r in self.by_tag.get(tag, []) if doc_ids is None or r.doc_id in doc_ids]


class FakeKeywordStore:
    def __init__(self, by_tag: dict[str, list[SearchResult]]) -> None:
        self.by_tag = by_tag

    def scan_chunks(self, search_filter: Any, fields: list[str]) -> list[dict[str, Any]]:
        tag = search_filter.any_of["tags"][0]
        return [{"doc_id": r.doc_id, "source": r.source, "pages": r.pages, "slides": [],
                 "elements": [{"type": "title", "text": f"Section of {r.doc_id}"}]}
                for r in self.by_tag.get(tag, [])]


def make_tools(by_tag: dict[str, list[SearchResult]] | None = None) -> tuple[DocgenTools,
                                                                             FakeRetriever]:
    by_tag = by_tag or {
        "t:task": [result("c1", "doc-report", "Flash point 42.5 °C."),
                   result("c2", "doc-cert", "Freezing point -51.2 °C.", "cert_scan.docx")],
        "t:ref": [result("r1", "doc-spec", "Flash point min 38.0 °C.", "spec.pdf")],
    }
    retriever = FakeRetriever(by_tag)
    return DocgenTools(retriever, FakeKeywordStore(by_tag), ToolRecorder()), retriever  # type: ignore[arg-type]


def role_of(info: AgentInfo) -> str:
    props = info.output_tools[0].parameters_json_schema.get("properties", {}) if (
        info.output_tools) else {}
    if "valid" in props:
        return "validator"
    if "question_for_human" in props:
        return "escalation_writer"
    if "answers" in props:
        return "harmonizer"
    if any(t.name == "answer_question" for t in info.function_tools):
        return "orchestrator"
    return "answerer"


def tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]


def output(info: AgentInfo, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def call(tool: str, **args: Any) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool, args)])


Script = Callable[[str, list[ModelMessage], AgentInfo], ModelResponse]


def scripted_model(script: Script) -> FunctionModel:
    return FunctionModel(lambda messages, info: script(role_of(info), messages, info))
