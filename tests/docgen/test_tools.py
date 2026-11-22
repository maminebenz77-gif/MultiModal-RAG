from multimodal_rag.docgen.table_query import Filter, tables_from_markdown
from multimodal_rag.docgen.tools import DocgenTools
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


_LOG = """| Sample | Tank | Free water (ppm) |
| --- | --- | --- |
| S1 | T-1 | 12 |
| S2 | T-4 | 44 |
| S3 | T-4 | 18 |"""


def _tools_with_log() -> DocgenTools:
    tools, _ = make_tools()
    # Seed the per-run table cache instead of faking a full index scan.
    tools._tables["doc-report"] = tables_from_markdown([_LOG])
    return tools


def test_query_table_ignores_a_sort_column_that_does_not_exist_and_says_so() -> None:
    """Refusing the whole query over one wrong sort column made an agent conclude
    the value was not in the table (round 3, fuel-d5-q5)."""
    tools = _tools_with_log()

    text = tools.query_table("doc-report", [Filter("Tank", "=", "T-4")], "Date", True, 10, [TASK])

    assert text.startswith("2 of 3 rows matched.")  # graph.py reads the count first
    assert "There is no column 'Date', so the rows are not sorted" in text
    assert "| S2 | T-4 | 44 |" in text


def test_query_table_still_refuses_when_a_filter_column_does_not_exist() -> None:
    tools = _tools_with_log()

    text = tools.query_table("doc-report", [Filter("Colour", "=", "red")], None, False, 10, [TASK])

    assert text.startswith("No table in this document has the columns Colour")


def test_a_cut_off_result_says_the_rest_was_not_read_and_how_to_filter_instead() -> None:
    """An agent paged the newest rows of 650 and never saw the failing sample
    (round 3, fuel-d4-q6)."""
    tools = _tools_with_log()

    cut = tools.query_table("doc-report", [Filter("Tank", "=", "T-4")], None, False, 1, [TASK])
    whole = tools.query_table("doc-report", [Filter("Tank", "=", "T-4")], None, False, 10, [TASK])

    assert "2 of 3 rows matched; showing 1." in cut
    assert "The other 1 matched rows were not read" in cut
    assert "not read" not in whole
