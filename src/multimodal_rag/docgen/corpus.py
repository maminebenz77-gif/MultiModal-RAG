"""inspect_corpus: what documents a docgen source holds and how each is
structured -- file names, types, page/slide counts, section headings, table
column headers, how many images -- WITHOUT their content.

The point is to let a model narrow a search to a few documents by what they
are ("the scanned certificate", "the additive register") before searching,
instead of always searching a whole source and hoping the right document
wins the ranking. tools.py's search() takes the doc_ids this returns.

Built from what the index already stores (chunk element snapshots), not
from files on disk: a docgen source can be a tag reused from an earlier
ingestion whose folder no longer exists.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePath

from ..stores.base import KeywordStore
from ..stores.filters import SearchFilter

_FIELDS = [
    "doc_id",
    "source",
    "pages",
    "slides",
    "elements.type",
    "elements.text",
    "elements.page",
    "elements.slide",
]

_ROWS_PER_TABLE_ELEMENT = 30
"""Mirrors ingestion/tabular.py's ROWS_PER_ELEMENT -- a spreadsheet is
indexed as one table element per 30-row batch, so batches x 30 is a fair
row-count estimate."""

_MAX_HEADINGS = 20
_MAX_TABLE_SHAPES = 6


@dataclass
class DocumentOutline:
    doc_id: str
    filename: str
    file_type: str
    pages: int = 0
    slides: int = 0
    headings: list[str] = field(default_factory=list)
    table_headers: list[str] = field(default_factory=list)
    table_count: int = 0
    image_count: int = 0

    def describe(self) -> str:
        size = (
            f"{self.pages} pages" if self.pages else f"{self.slides} slides" if self.slides else ""
        )
        if self.file_type == "XLSX":
            size = f"about {self.table_count * _ROWS_PER_TABLE_ELEMENT} rows"
        lines = [
            f"- doc_id={self.doc_id} | {self.filename} | {self.file_type}"
            + (f", {size}" if size else "")
        ]
        if self.headings:
            lines.append("    sections: " + "; ".join(self.headings[:_MAX_HEADINGS]))
        if self.table_headers:
            lines.append(
                f"    tables ({self.table_count}): columns "
                + " || ".join(self.table_headers[:_MAX_TABLE_SHAPES])
            )
        if self.image_count:
            lines.append(
                f"    images: {self.image_count} (scanned/embedded; their text is searchable)"
            )
        return "\n".join(lines)


def build_outline(keyword_store: KeywordStore, tag: str) -> list[DocumentOutline]:
    rows = keyword_store.scan_chunks(SearchFilter(any_of={"tags": [tag]}), _FIELDS)
    by_doc: dict[str, DocumentOutline] = {}
    seen_elements: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        doc_id = row["doc_id"]
        filename = PurePath(row["source"]).name
        outline = by_doc.setdefault(
            doc_id,
            DocumentOutline(
                doc_id=doc_id,
                filename=filename,
                file_type=PurePath(filename).suffix.lstrip(".").upper() or "?",
            ),
        )
        outline.pages = max([outline.pages, *row.get("pages", [])])
        outline.slides = max([outline.slides, *row.get("slides", [])])
        for element in row.get("elements", []):
            text = (element.get("text") or "").strip()
            # Parent and child chunks both snapshot the same elements --
            # dedupe so nothing is counted twice.
            key = (element.get("type", ""), text[:200])
            if key in seen_elements[doc_id]:
                continue
            seen_elements[doc_id].add(key)
            kind = element.get("type")
            if kind == "title" and text:
                outline.headings.append(text[:90])
            elif kind == "table" and text:
                outline.table_count += 1
                header = text.splitlines()[0].strip()
                if header not in outline.table_headers:
                    outline.table_headers.append(header[:200])
            elif kind in ("image", "chart"):
                outline.image_count += 1
    return sorted(by_doc.values(), key=lambda o: o.filename)
