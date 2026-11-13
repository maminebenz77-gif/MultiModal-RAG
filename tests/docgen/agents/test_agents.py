"""The shared agents, the pure-Pydantic orchestrator, and the hybrid graph,
run for real against a scripted model (see fakes.py) -- real tools, real
output validators, real graph routing; only the LLM is scripted."""

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic_ai.messages import ModelMessage, ModelResponse, RetryPromptPart, TextPart
from pydantic_ai.models.function import AgentInfo

from multimodal_rag.docgen.agents import build_agents
from multimodal_rag.docgen.agents.deps import AnswerDeps, HumanReply
from multimodal_rag.docgen.hybrid_graph import build_hybrid_graph
from multimodal_rag.docgen.pydantic_agent import build_orchestrator, run_pydantic_docgen
from multimodal_rag.docgen.state import DocGenState, EscalationNote
from tests.docgen.agents.fakes import (
    REF,
    TASK,
    call,
    make_tools,
    output,
    scripted_model,
    tool_returns,
)


class _Human:
    def __init__(self, hint: str) -> None:
        self.hint = hint
        self.asked: list[EscalationNote] = []

    def ask(self, question_id: str, question: str, note: EscalationNote) -> HumanReply:
        self.asked.append(note)
        return HumanReply("reformulate", self.hint)


def _draft(info: AgentInfo, answer: str) -> ModelResponse:
    return output(info, answer=answer, status="answered", reasoning_summary="from the cert")


def test_answerer_uses_inspect_and_scoped_search_and_hides_ask_human_without_a_human() -> None:
    offered: list[list[str]] = []

    def script(role: str, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append([t.name for t in info.function_tools])
        step = len(tool_returns(messages))
        if step == 0:
            return call("inspect_corpus")
        if step == 1:
            return call("search", query="freezing point", source="task_docs",
                        doc_ids=["doc-cert"])
        return _draft(info, "Freezing point -51.2 °C (cert_scan.docx).")

    tools, _ = make_tools()
    agents = build_agents(scripted_model(script))
    deps = AnswerDeps(tools=tools, sources=[TASK, REF], question_id="q1", question="Freezing?")

    result = agents.answerer.run_sync("Answer the question.", deps=deps)

    assert result.output.answer.startswith("Freezing point -51.2")
    assert "ask_human" not in offered[0]  # hybrid mode: escalation belongs to the graph
    assert [c.chunk.doc_id for c in deps.evidence] == ["doc-cert"]
    assert [e.tool for e in tools.recorder.events] == ["inspect_corpus", "search"]


def test_answerer_self_validates_then_asks_the_human_after_three_rejections() -> None:
    """Pure-Pydantic mode: the output validator rejects 3 times; the third
    rejection tells the model to call ask_human; the human's hint comes back
    as the tool result; the next answer is accepted."""
    verdicts = iter([False, False, False, True])
    saw_nudge: list[bool] = []

    def script(role: str, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if role == "validator":
            return output(info, valid=next(verdicts), reason="value not in the evidence")
        retries = [p for m in messages for p in m.parts if isinstance(p, RetryPromptPart)]
        returns = tool_returns(messages)
        if not returns:
            return call("search", query="flash point", source="task_docs")
        if retries and "call ask_human" in str(retries[-1].content) and not any(
                r.tool_name == "ask_human" for r in returns):
            saw_nudge.append(True)
            return call("ask_human", what_i_searched="flash point", what_i_found="42.5 °C",
                        why_not_enough="which method?", question_for_human="Which method?")
        return _draft(info, "Flash point 42.5 °C.")

    tools, _ = make_tools()
    human = _Human("Use the Tag closed cup value.")
    agents = build_agents(scripted_model(script))
    deps = AnswerDeps(tools=tools, sources=[TASK], question_id="q1", question="Flash point?",
                      human=human)

    result = agents.answerer.run_sync("Answer the question.", deps=deps)

    assert result.output.answer == "Flash point 42.5 °C."
    assert saw_nudge == [True]
    assert deps.validation_failures == 3 and deps.human_asks == 1
    assert human.asked[0]["question_for_human"] == "Which method?"
    assert deps.human_guidance == "Use the Tag closed cup value."


def test_orchestrator_cannot_finish_until_every_question_is_answered() -> None:
    def script(role: str, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if role == "validator":
            return output(info, valid=True, reason="ok")
        if role == "harmonizer":
            return output(info, answers=[{"question_id": "q1", "text": "Harmonized q1."},
                                         {"question_id": "q2", "text": "Harmonized q2."}])
        if role == "orchestrator":
            done = {r.args_as_dict()["question_id"] for m in messages for r in m.parts
                    if getattr(r, "tool_name", "") == "answer_question" and hasattr(r, "args")}
            if "q1" not in done:
                return call("answer_question", question_id="q1")
            retried = any(isinstance(p, RetryPromptPart) for m in messages for p in m.parts)
            if not retried:
                # Tries to stop early -- the output validator must refuse.
                return ModelResponse(parts=[TextPart("All done.")])
            if "q2" not in done:
                return call("answer_question", question_id="q2", related_context="q1: 42.5")
            return ModelResponse(parts=[TextPart("All done.")])
        if not tool_returns(messages):
            return call("search", query="x", source="task_docs")
        return _draft(info, "An answer.")

    tools, _ = make_tools()
    agents = build_agents(scripted_model(script))
    questions: list[Any] = [
        {"id": "q1", "text": "Flash point?", "sources_required": ["task_docs"], "status": "pending"},
        {"id": "q2", "text": "Is it ok?", "sources_required": ["task_docs"], "status": "pending"},
    ]

    results = run_pydantic_docgen(agents, build_orchestrator(agents.model), tools, [TASK],
                                  questions, human=None)

    assert {qid: r.text for qid, r in results.items()} == {"q1": "Harmonized q1.",
                                                           "q2": "Harmonized q2."}


def _state() -> DocGenState:
    return {
        "sources": [TASK], "answers": {}, "current": None, "output_path": None,
        "questions": [{"id": "q1", "text": "Flash point?", "sources_required": ["task_docs"],
                       "status": "pending"}],
        "configuration": {"template": "", "format": "docx", "confirmed": True, "max_retries": 3},
        "review": {"decision": "pending", "flagged_question_ids": [], "guidance": None},
        "usage": {"llm_calls": 0}, "request": {"text": "", "corrections": []},
    }


def test_hybrid_graph_escalates_with_the_writer_agents_note_and_uses_the_humans_hint(
        tmp_path: Any) -> None:
    verdicts = iter([False, False, False, True])
    guidance_seen: list[bool] = []

    def script(role: str, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if role == "validator":
            return output(info, valid=next(verdicts), reason="not grounded")
        if role == "escalation_writer":
            return output(info, what_i_searched="flash point", what_i_found="42.5 °C in report",
                          why_not_enough="method unclear", question_for_human="Which method?")
        if role == "harmonizer":
            return output(info, answers=[{"question_id": "q1", "text": "Final."}])
        if not tool_returns(messages):
            guidance_seen.append("GUIDANCE FROM A HUMAN" in (info.instructions or ""))
            return call("search", query="flash point", source="task_docs")
        return _draft(info, "Flash point 42.5 °C.")

    tools, _ = make_tools()
    graph = build_hybrid_graph(build_agents(scripted_model(script)), tools,
                               checkpointer=InMemorySaver(), output_dir=tmp_path)
    config: Any = {"configurable": {"thread_id": "t1"}}

    paused = graph.invoke(_state(), config)
    payload = paused["__interrupt__"][0].value
    assert payload["kind"] == "ask_human" and payload["question_id"] == "q1"
    assert payload["message"]["question_for_human"] == "Which method?"
    assert len(payload["attempts"]) == 3

    review = graph.invoke(Command(resume={"action": "reformulate", "text": "Tag closed cup."}),
                          config)
    assert review["__interrupt__"][0].value["kind"] == "human_review"
    final = graph.invoke(Command(resume={"action": "approve", "question_ids": [], "text": ""}),
                         config)

    assert final["questions"][0]["status"] == "answered"
    assert final["answers"]["q1"]["text"] == "Final."
    assert guidance_seen == [False, False, False, True]  # only the post-hint attempt is steered


def test_new_tools_are_offered_only_when_their_switch_is_on_and_feed_the_evidence() -> None:
    from multimodal_rag.docgen.enhancements import Enhancements

    offered: list[list[str]] = []

    def script(role: str, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append([t.name for t in info.function_tools])
        if "query_table" in offered[-1] and not tool_returns(messages):
            return call("query_table", doc_id="doc-report",
                        filters=[{"column": "Engine", "op": "=", "value": "E-1"}])
        return _draft(info, "An answer.")

    tools, _ = make_tools()
    agents = build_agents(scripted_model(script))
    plain = AnswerDeps(tools=tools, sources=[TASK], question_id="q1", question="?")
    agents.answerer.run_sync("Answer the question.", deps=plain)
    assert "query_table" not in offered[0] and "inspect_image" not in offered[0]

    offered.clear()
    enhanced = AnswerDeps(tools=tools, sources=[TASK], question_id="q1", question="?",
                          brief="I review reports.",
                          enhancements=Enhancements.of("table_tool", "image_tool", "answer_rules"))
    agents.answerer.run_sync("Answer the question.", deps=enhanced)
    assert {"query_table", "inspect_image"} <= set(offered[0])
    assert any(c.chunk.source == "table query" for c in enhanced.evidence)
    assert tools.recorder.events[-1].tool == "query_table"
