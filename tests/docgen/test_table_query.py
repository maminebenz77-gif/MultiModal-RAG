from multimodal_rag.docgen.table_query import (
    Filter,
    pick_table,
    query,
    tables_from_markdown,
)

_BATCH_1 = """| Sample | Engine | Hours | Fe (ppm) | Remarks |
| --- | --- | --- | --- | --- |
| S1 | E-1 | 10 | 1.2 | |
| S2 | E-2 | 20 | 0.4 | Routine |"""

_BATCH_2 = """| Sample | Engine | Hours | Fe (ppm) | Remarks |
| --- | --- | --- | --- | --- |
| S2 | E-2 | 20 | 0.4 | Routine |
| S3 | E-1 | 1,140 | 3.4 | above limit -- resample |"""


def test_batches_with_the_same_header_regroup_into_one_table_without_duplicates() -> None:
    other = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    tables = tables_from_markdown([_BATCH_1, _BATCH_2, other])

    assert [len(t.rows) for t in tables] == [3, 1]  # largest first; S2 kept once
    assert tables[0].header[3] == "Fe (ppm)"


def test_filter_and_sort_find_the_latest_row_for_one_engine() -> None:
    table = tables_from_markdown([_BATCH_1, _BATCH_2])[0]

    rows, matched = query(table, [Filter("Engine", "=", "E-1")], "Hours", True, 1)

    assert matched == 2
    assert rows[0][0] == "S3"  # 1,140 sorts numerically above 10


def test_contains_and_numeric_comparisons() -> None:
    table = tables_from_markdown([_BATCH_1, _BATCH_2])[0]

    flagged, _ = query(table, [Filter("Remarks", "contains", "limit")], None, False, 10)
    high, _ = query(table, [Filter("Fe", ">", "1")], None, False, 10)  # "Fe" finds "Fe (ppm)"

    assert [r[0] for r in flagged] == ["S3"]
    assert [r[0] for r in high] == ["S1", "S3"]


def test_pick_table_needs_every_named_column() -> None:
    tables = tables_from_markdown([_BATCH_1, "| A | B |\n| --- | --- |\n| 1 | 2 |"])

    assert pick_table(tables, ["Engine", "Hours"]) is tables[0]
    assert pick_table(tables, ["Engine", "Colour"]) is None
