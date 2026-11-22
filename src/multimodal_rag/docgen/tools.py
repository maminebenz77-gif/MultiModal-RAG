"""The capabilities every docgen variant gets: inspect_corpus, search, and the
opt-in inspect_image / query_table (docgen/enhancements.py).

Framework-neutral on purpose. The LangGraph variant calls these from graph
nodes; the Pydantic AI agents (docgen/agents/) wrap the very same methods as
tools. One implementation means a difference in results between variants
can't come from one of them quietly having a better search.

Every call is written to a ToolRecorder. That record is what lets the
comparison harness PROVE a tool was really used -- e.g. that a doc_ids
filter actually narrowed the results -- instead of assuming it from the
code.
"""

from __future__ import annotations

import base64
import hashlib
import threading
import time
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any

from ..providers.base import VisionProvider
from ..retrieval.retriever import Retriever
from ..retrieval.schema import RetrievalMethod
from ..stores.base import KeywordStore
from ..stores.filters import SearchFilter
from ..stores.schema import SearchResult
from . import table_query
from .corpus import DocumentOutline, build_outline
from .nodes.retrieval import RetrievedChunk
from .sources import SourceRole, SourceSpec

DEFAULT_TOP_K = 5


@dataclass
class ToolEvent:
    tool: str
    question_id: str | None
    args: dict[str, Any]
    result: dict[str, Any]
    at: float = field(default_factory=time.time)


class ToolRecorder:
    """Thread-safe: LangGraph nodes and Pydantic AI's sync tools both run on
    worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[ToolEvent] = []

    def record(self, event: ToolEvent) -> None:
        with self._lock:
            self.events.append(event)


@dataclass
class SearchOutcome:
    chunks: list[RetrievedChunk]
    note: str | None = None
    """Set when the request was adjusted (unknown doc_ids dropped, an unknown
    source) -- shown to the model so it learns why, rather than silently
    getting different results than it asked for."""


class DocgenTools:
    def __init__(
        self,
        retriever: Retriever,
        keyword_store: KeywordStore,
        recorder: ToolRecorder | None = None,
        top_k: int = DEFAULT_TOP_K,
        vision: VisionProvider | None = None,
    ) -> None:
        self._vision = vision
        self._retriever = retriever
        self._keyword_store = keyword_store
        self.recorder = recorder or ToolRecorder()
        self._top_k = top_k
        self._outlines: dict[str, list[DocumentOutline]] = {}
        self._tables: dict[str, list[table_query.Table]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ inspect

    def outline(self, source: SourceSpec) -> list[DocumentOutline]:
        # A source's documents don't change during a run -- cache per tag.
        with self._lock:
            if source.tag not in self._outlines:
                self._outlines[source.tag] = build_outline(self._keyword_store, source.tag)
            return self._outlines[source.tag]

    def inspect_corpus(self, sources: list[SourceSpec], question_id: str | None = None) -> str:
        parts = []
        doc_count = 0
        for source in sources:
            try:
                outlines = self.outline(source)
            except NotImplementedError:
                outlines = []
            doc_count += len(outlines)
            body = "\n".join(o.describe() for o in outlines) or "- (no documents)"
            parts.append(f"## Source: {source.role}\n{body}")
        text = "\n\n".join(parts)
        self.recorder.record(
            ToolEvent(
                "inspect_corpus",
                question_id,
                {"sources": [s.role for s in sources]},
                {"documents": doc_count, "chars": len(text)},
            )
        )
        return text

    # ------------------------------------------------------------- search

    def search(
        self,
        query: str,
        source: SourceSpec,
        doc_ids: list[str] | None = None,
        question_id: str | None = None,
    ) -> SearchOutcome:
        """Search one source. `doc_ids` narrows it to those documents; ids that
        don't belong to this source are dropped, and if none are left the
        whole source is searched -- reported back in `note` either way."""
        note = None
        applied: list[str] | None = None
        if doc_ids:
            try:
                known = {o.doc_id for o in self.outline(source)}
            except NotImplementedError:
                known = set(doc_ids)
            applied = [d for d in doc_ids if d in known]
            dropped = [d for d in doc_ids if d not in known]
            if not applied:
                applied = None
                note = (
                    f"None of the requested doc_ids belong to source '{source.role}', so the "
                    "whole source was searched. Use doc_ids from inspect_corpus."
                )
            elif dropped:
                note = f"Ignored doc_ids not in source '{source.role}': {', '.join(dropped)}."
        results = self._retriever.retrieve(
            query,
            method=RetrievalMethod.HYBRID_RRF,
            top_k=self._top_k,
            # retrieve()'s doc_ids is merged with (so can only narrow) the tag
            # filter -- a doc_id can never pull in another source's documents.
            doc_ids=applied,
            search_filter=SearchFilter(any_of={"tags": [source.tag]}),
        )
        chunks = [RetrievedChunk(chunk=r, source_role=source.role) for r in results]
        self.recorder.record(
            ToolEvent(
                "search",
                question_id,
                {
                    "query": query,
                    "source": source.role,
                    "doc_ids_requested": doc_ids or [],
                    "doc_ids_applied": applied or [],
                },
                {"n_results": len(chunks), "result_doc_ids": sorted({r.doc_id for r in results})},
            )
        )
        return SearchOutcome(chunks, note)

    def search_sources(
        self,
        query: str,
        sources: list[SourceSpec],
        doc_ids: list[str] | None = None,
        question_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """The fixed-step version the LangGraph variant uses: one search per
        source, each narrowed to whichever of `doc_ids` belong to it."""
        chunks: list[RetrievedChunk] = []
        for source in sources:
            ids = doc_ids
            if doc_ids:
                try:
                    known = {o.doc_id for o in self.outline(source)}
                    ids = [d for d in doc_ids if d in known] or None
                except NotImplementedError:
                    pass
            chunks.extend(self.search(query, source, ids, question_id).chunks)
        return chunks

    # ------------------------------------------------- documents, opened

    def _source_of(self, doc_id: str, sources: list[SourceSpec]) -> SourceSpec | None:
        for source in sources:
            try:
                if any(o.doc_id == doc_id for o in self.outline(source)):
                    return source
            except NotImplementedError:
                return None
        return None

    def inspect_image(
        self, doc_id: str, question: str, sources: list[SourceSpec], question_id: str | None = None
    ) -> str:
        """Re-read the images of one document with a specific question. The
        index already holds each image's general transcription; asking the
        vision model the actual question (which value, which row) is what
        recovers a number the general pass skipped or misread."""
        source = self._source_of(doc_id, sources)
        if source is None:
            return (
                f"No document {doc_id!r} in the available sources. Use doc_ids from inspect_corpus."
            )
        rows = self._keyword_store.scan_chunks(
            SearchFilter(any_of={"tags": [source.tag], "doc_id": [doc_id]}),
            ["source", "elements.type", "elements.image_base64"],
        )
        images: dict[str, tuple[str, bytes]] = {}
        for row in rows:
            for element in row.get("elements", []):
                data = element.get("image_base64")
                if element.get("type") in ("image", "chart") and data:
                    raw = base64.b64decode(data)
                    images.setdefault(
                        hashlib.sha1(raw).hexdigest(), (PurePath(row["source"]).name, raw)
                    )
        if not images:
            text = f"Document {doc_id} contains no images."
        else:
            if self._vision is None:
                from ..providers.factory import get_vision

                self._vision = get_vision()
            prompt = (
                "Answer the QUESTION using only what is visible in this image. Quote every "
                "relevant value exactly as printed, with its unit and its row/column label. "
                "If the image does not show it, say so.\n\nQUESTION: " + question
            )
            parts = []
            for i, (name, raw) in enumerate(list(images.values())[:3], start=1):
                parts.append(f"[image {i} in {name}] {self._vision.describe(raw, prompt)}")
            text = "\n\n".join(parts)
        self.recorder.record(
            ToolEvent(
                "inspect_image",
                question_id,
                {"doc_id": doc_id, "question": question},
                {"images": len(images), "chars": len(text)},
            )
        )
        return text

    def query_table(
        self,
        doc_id: str,
        filters: list[table_query.Filter],
        sort_by: str | None,
        descending: bool,
        limit: int,
        sources: list[SourceSpec],
        question_id: str | None = None,
    ) -> str:
        """Exact filter / sort / limit over a spreadsheet's rows (table_query.py)."""
        source = self._source_of(doc_id, sources)
        if source is None:
            return (
                f"No document {doc_id!r} in the available sources. Use doc_ids from inspect_corpus."
            )
        # One read of a workbook per run: rebuilding its tables means
        # scanning every chunk of the document, which is heavy on the store.
        with self._lock:
            tables = self._tables.get(doc_id)
        if tables is None:
            rows = self._keyword_store.scan_chunks(
                SearchFilter(any_of={"tags": [source.tag], "doc_id": [doc_id]}),
                ["elements.type", "elements.text"],
            )
            blocks = [
                e.get("text") or ""
                for r in rows
                for e in r.get("elements", [])
                if e.get("type") == "table"
            ]
            tables = table_query.tables_from_markdown(blocks)
            with self._lock:
                self._tables[doc_id] = tables
        wanted = [f.column for f in filters] + ([sort_by] if sort_by else [])
        table = table_query.pick_table(tables, wanted)
        sort_note = ""
        if table is None and sort_by:
            # A sort column that doesn't exist used to refuse the whole query, and an
            # agent read that refusal as "the value is not in the table" (round 3,
            # fuel-d5-q5). Sorting is optional; the filters are what must match.
            table = table_query.pick_table(tables, [f.column for f in filters])
            if table is not None:
                sort_note = (
                    f"There is no column {sort_by!r}, so the rows are not sorted. "
                    "Columns are: " + ", ".join(table.header) + ".\n"
                )
                sort_by = None
        if table is None:
            text = (
                "No table in this document has the columns " + ", ".join(wanted) + ". "
                "Available tables: " + " || ".join(" | ".join(t.header) for t in tables[:4])
            )
            matched = 0
        else:
            found, matched = table_query.query(
                table, filters, sort_by, descending, max(1, min(limit, 50))
            )
            # The count stays the first line: graph.py checks it ("0 of ...").
            text = (
                f"{matched} of {len(table.rows)} rows matched"
                + (f"; showing {len(found)}" if matched > len(found) else "")
                + ".\n"
                + sort_note
                + (table_query.partial_note(matched, len(found)) if matched > len(found) else "")
                + "\n"
                + (
                    table_query.to_markdown(table.header, found)
                    if found
                    else "Why nothing matched:\n" + table_query.explain_no_match(table, filters)
                )
            )
        self.recorder.record(
            ToolEvent(
                "query_table",
                question_id,
                {
                    "doc_id": doc_id,
                    "filters": [vars(f) for f in filters],
                    "sort_by": sort_by,
                    "descending": descending,
                    "limit": limit,
                },
                {"matched": matched, "chars": len(text)},
            )
        )
        return text


def as_evidence(text: str, doc_id: str, label: str, role: SourceRole) -> RetrievedChunk:
    """Wrap a tool's answer (an image reading, a table query) as one more piece
    of evidence, so the draft and the validator see it like any passage."""
    result = SearchResult(
        chunk_id=f"{label}:{doc_id}:{hashlib.sha1(text.encode()).hexdigest()[:8]}",
        score=1.0,
        text=text,
        source=label,
        doc_id=doc_id,
        element_types=["tool"],
    )
    return RetrievedChunk(chunk=result, source_role=role)


def sources_for(roles: list[str], sources: list[SourceSpec]) -> list[SourceSpec]:
    return [s for s in sources if s.role in roles]


def role_of(value: str) -> SourceRole | None:
    return value if value in ("task_docs", "reference_kb") else None  # type: ignore[return-value]
