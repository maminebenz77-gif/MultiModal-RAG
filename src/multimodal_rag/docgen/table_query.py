"""Row-level questions over a spreadsheet that similarity search can't answer.

Search returns the passages most *similar* to a query; a spreadsheet is indexed
as 30-row markdown batches (ingestion/tabular.py). "The latest reading for
engine X" or "every row whose remarks mention a limit" are not similarity
questions -- the right row can sit in any batch, next to thousands of
near-identical ones. This module rebuilds a document's tables from those
batches (every batch repeats its header, so rows regroup by header) and
answers filter / sort / limit questions on them, exactly.

Pure functions over strings, no I/O -- the index read lives in tools.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*")
OPERATORS = ("=", "!=", "contains", ">", ">=", "<", "<=")


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]


@dataclass
class Filter:
    column: str
    op: str
    value: str


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tables_from_markdown(blocks: list[str]) -> list[Table]:
    """Regroup markdown table blocks by header; duplicate rows (the same batch
    seen in a parent and a child chunk) are kept once, in first-seen order."""
    by_header: dict[tuple[str, ...], Table] = {}
    seen: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip().startswith("|")]
        if len(lines) < 2:
            continue
        header = tuple(_cells(lines[0]))
        table = by_header.setdefault(header, Table(list(header), []))
        known = seen.setdefault(header, set())
        for line in lines[1:]:
            row = _cells(line)
            if all(set(c) <= {"-", ":"} for c in row):  # the |---| separator
                continue
            key = tuple(row)
            if key not in known:
                known.add(key)
                table.rows.append(row)
    return sorted(by_header.values(), key=lambda t: -len(t.rows))


def _number(text: str) -> float | None:
    match = _NUMBER.search(text)
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _column(table: Table, name: str) -> int | None:
    wanted = name.strip().lower()
    for i, h in enumerate(table.header):
        if h.lower() == wanted:
            return i
    for i, h in enumerate(table.header):  # "Fe" matches "Fe (ppm)"
        if h.lower().startswith(wanted) or wanted in h.lower():
            return i
    return None


def _matches(cell: str, f: Filter) -> bool:
    if f.op == "contains":
        return f.value.lower() in cell.lower()
    if f.op in ("=", "!="):
        equal = cell.strip().lower() == f.value.strip().lower()
        return equal if f.op == "=" else not equal
    a, b = _number(cell), _number(f.value)
    if a is None or b is None:
        return False
    return {">": a > b, ">=": a >= b, "<": a < b, "<=": a <= b}[f.op]


def pick_table(tables: list[Table], columns: list[str]) -> Table | None:
    """The largest table that has every column the query names."""
    for table in tables:
        if all(_column(table, c) is not None for c in columns):
            return table
    return None


def query(
    table: Table, filters: list[Filter], sort_by: str | None, descending: bool, limit: int
) -> tuple[list[list[str]], int]:
    """Returns (rows, number of rows that matched before the limit)."""
    rows = table.rows
    for f in filters:
        idx = _column(table, f.column)
        if idx is None:
            continue
        rows = [r for r in rows if idx < len(r) and _matches(r[idx], f)]
    matched = len(rows)
    if sort_by:
        idx = _column(table, sort_by)
        if idx is not None:

            def key(r: list[str]) -> tuple[int, float, str]:
                cell = r[idx] if idx < len(r) else ""
                n = _number(cell)
                return (0, n, "") if n is not None else (1, 0.0, cell)

            rows = sorted(rows, key=key, reverse=descending)
    return rows[:limit], matched


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def partial_note(matched: int, shown: int) -> str:
    """Said when the limit cut the result. In round 3 an agent paged the newest
    5-20 of 650 rows and never saw the one failing sample, then answered as if
    it had checked them all (fuel-d4-q6)."""
    return (
        f"The other {matched - shown} matched rows were not read. To check whether any "
        "row has a given value, add a filter on that column (a number compared with "
        "a limit, or a text that contains a word) instead of reading more rows.\n"
    )


def explain_no_match(table: Table, filters: list[Filter]) -> str:
    """What to tell the caller when nothing matched, so a retry can correct
    the query instead of repeating it: each filter's own match count, whether
    a numeric comparison was given a non-number, and real example values of
    every filtered column."""
    lines = []
    for f in filters:
        idx = _column(table, f.column)
        if idx is None:
            lines.append(
                f"- column {f.column!r} does not exist; columns are: " + ", ".join(table.header)
            )
            continue
        if f.op in (">", ">=", "<", "<=") and _number(f.value) is None:
            lines.append(f"- {f.column} {f.op} {f.value!r}: the value must be a number")
        alone = sum(1 for r in table.rows if idx < len(r) and _matches(r[idx], f))
        examples: list[str] = []
        for r in table.rows:
            v = r[idx] if idx < len(r) else ""
            if v and v not in examples:
                examples.append(v)
            if len(examples) == 8:
                break
        lines.append(
            f"- {f.column} {f.op} {f.value!r} alone matches {alone} rows; example values "
            f"in this column: {', '.join(examples)}"
        )
    return "\n".join(lines)
