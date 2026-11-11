from tests.docgen.agents.fakes import REF, TASK, make_tools


def test_inspect_corpus_lists_each_document_with_its_id_and_records_the_call() -> None:
    tools, _ = make_tools()

    outline = tools.inspect_corpus([TASK, REF], question_id="q1")

    assert "doc_id=doc-report | report.pdf | PDF" in outline
    assert "doc_id=doc-cert | cert_scan.docx | DOCX" in outline
    assert "## Source: reference_kb" in outline and "doc_id=doc-spec" in outline
    [event] = tools.recorder.events
    assert (event.tool, event.question_id, event.result["documents"]) == ("inspect_corpus", "q1", 3)


def test_search_with_doc_ids_narrows_the_backend_query_to_those_documents() -> None:
    tools, retriever = make_tools()

    outcome = tools.search("freezing point", TASK, doc_ids=["doc-cert"], question_id="q1")

    assert retriever.calls[-1]["doc_ids"] == ["doc-cert"]
    assert [c.chunk.doc_id for c in outcome.chunks] == ["doc-cert"]
    assert outcome.note is None
    event = tools.recorder.events[-1]
    assert event.args["doc_ids_applied"] == ["doc-cert"]
    assert event.result["result_doc_ids"] == ["doc-cert"]


def test_search_falls_back_to_the_whole_source_when_no_doc_id_belongs_to_it() -> None:
    """A doc_id from another source must never silently return nothing --
    the model is told, and gets the unscoped search instead."""
    tools, retriever = make_tools()

    outcome = tools.search("flash point", TASK, doc_ids=["doc-spec"])

    assert retriever.calls[-1]["doc_ids"] is None
    assert len(outcome.chunks) == 2
    assert outcome.note is not None and "whole source" in outcome.note


def test_search_sources_gives_each_source_only_its_own_doc_ids() -> None:
    """The LangGraph variant's fixed step: one doc_ids list chosen from the
    outline, split per source -- the reference search must not be emptied
    by task-only ids."""
    tools, retriever = make_tools()

    chunks = tools.search_sources("flash point", [TASK, REF], doc_ids=["doc-report", "doc-spec"])

    assert [c["doc_ids"] for c in retriever.calls] == [["doc-report"], ["doc-spec"]]
    assert {c.chunk.doc_id for c in chunks} == {"doc-report", "doc-spec"}
