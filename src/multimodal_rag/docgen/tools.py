"""The two capabilities every docgen variant gets: inspect_corpus and search.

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

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..retrieval.retriever import Retriever
from ..retrieval.schema import RetrievalMethod
from ..stores.base import KeywordStore
from ..stores.filters import SearchFilter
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
    ) -> None:
        self._retriever = retriever
        self._keyword_store = keyword_store
        self.recorder = recorder or ToolRecorder()
        self._top_k = top_k
        self._outlines: dict[str, list[DocumentOutline]] = {}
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


def sources_for(roles: list[str], sources: list[SourceSpec]) -> list[SourceSpec]:
    return [s for s in sources if s.role in roles]


def role_of(value: str) -> SourceRole | None:
    return value if value in ("task_docs", "reference_kb") else None  # type: ignore[return-value]
