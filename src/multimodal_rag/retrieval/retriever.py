"""Retriever: constructed once with its dependencies (stores, embedder,
optional reranker), called many times with different queries/methods —
method selection happens per call via the `method` parameter, not by
swapping which Retriever you constructed.

Every retrieve() call is traced (see tracing.py) -- one "retriever" span
covering the whole call, with the actual embedder/vector-search/
keyword-search/reranker calls each as their own child span, so a trace shows real
per-step timing rather than one undifferentiated duration. This is a
no-op when Langfuse isn't configured (see tracing.py's own contract), so
it costs nothing here -- one cheap None-check per call -- when tracing
is off, which is true for the vast majority of callers (run_eval.py,
demo.py, most tests).
"""

import math
from datetime import UTC, date, datetime
from typing import Any

from ..providers.base import EmbeddingProvider, Reranker
from ..providers.schema import EmbeddingVector
from ..similarity import cosine_similarity
from ..stores.base import KeywordStore, VectorStore
from ..stores.filters import SearchFilter, merge
from ..stores.schema import SearchResult
from ..tracing import traced_span, update_span_output
from .schema import RetrievalMethod

_TEXT_PREVIEW_LENGTH = 300
"""A trace should be legible in the Langfuse UI, not a dump of the full
resolved parent text (up to 8000 characters -- see
_resolve_parent_context) or the chunk's full base64-image-bearing
elements. A preview is what you'd actually want to eyeball; the real
content is still one click away in the app itself."""


def _summarize_results(results: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {
            # Readable fields first: Langfuse shows the start of each item,
            # and a 100-character chunk id there told a reader nothing.
            "source": r.source,
            "pages": r.pages,
            "slides": r.slides,
            "text_preview": r.text[:_TEXT_PREVIEW_LENGTH],
            "score": r.score,
            # The rest of DocumentMetadata (see stores/schema.py's
            # SearchResult) -- visible here so a Langfuse trace shows
            # what a retrieved chunk actually carries (tags, who wrote
            # it, when, and its confidentiality level), not just its
            # score and a text preview.
            "tags": r.tags,
            "author": r.author,
            "doc_date": r.doc_date,
            "classification": r.classification,
            "private": r.private,
            "chunk_id": r.chunk_id,
        }
        for r in results
    ]


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        keyword_store: KeywordStore,
        embedder: EmbeddingProvider,
        reranker: Reranker | None = None,
        recency_tilt_weight: float = 0.1,
        recency_half_life_days: int = 180,
    ) -> None:
        self._vector_store = vector_store
        self._keyword_store = keyword_store
        self._embedder = embedder
        self._reranker = reranker
        # See Settings.recency_tilt_weight/recency_half_life_days -- kept as
        # constructor config, not read from Settings per call, so Retriever
        # stays plain dependency injection (like `reranker`) rather than
        # gaining a direct config-module dependency, and so a test can set
        # an exact weight without monkeypatching global settings.
        self._recency_tilt_weight = recency_tilt_weight
        self._recency_half_life_days = recency_half_life_days

    def retrieve(
        self,
        query: str,
        method: RetrievalMethod = RetrievalMethod.HYBRID_RRF,
        top_k: int = 5,
        rerank: bool = False,
        mmr_lambda: float = 0.5,
        rrf_k: int = 60,
        candidate_pool: int = 20,
        resolve_parent_context: bool = False,
        doc_ids: list[str] | None = None,
        search_filter: SearchFilter | None = None,
        collapse_families: bool = True,
    ) -> list[SearchResult]:
        with traced_span(
            # Method in the span NAME, not just metadata -- metadata is
            # real (confirmed live via the API), but Langfuse's default
            # trace-tree view doesn't surface it without expanding a
            # panel, so "which method ran" wasn't actually visible at a
            # glance. The name always shows.
            f"retrieve[{method.value}]",
            as_type="retriever",
            input=query,
            metadata={
                "method": method.value,
                "top_k": top_k,
                "rerank": rerank,
                # Without these, a child vector_search/elasticsearch_search
                # showing top_k=20 has no visible connection back to the
                # top_k=5 this call was actually asked for -- candidate_pool
                # is the reason the widened fetch happens at all, and
                # rrf_k/mmr_lambda are the fusion/selection parameters that
                # turn that wider pool into the final result, whichever of
                # them this method actually uses.
                "candidate_pool": candidate_pool,
                "rrf_k": rrf_k if method == RetrievalMethod.HYBRID_RRF else None,
                "mmr_lambda": mmr_lambda if method == RetrievalMethod.MMR else None,
            },
        ) as span:
            # doc_ids is sugar over the same SearchFilter mechanism --
            # built here and merged with whatever the caller passed in
            # `search_filter` directly (e.g. ScopedRetriever's mandatory
            # security clause). `is not None` (not truthy) so doc_ids=[]
            # keeps its old meaning -- "match no document" -- rather than
            # silently becoming "no filter"; see SearchFilter.any_of's
            # docstring.
            #
            # merge() intersects a field present in both -- so a caller's
            # `search_filter` can only ever NARROW what doc_ids already
            # allows, never replace or widen it. That property is what
            # makes it safe for ScopedRetriever to pass its security
            # filter through this exact parameter: nothing downstream
            # (not doc_ids, not the agent's own tool arguments) can
            # override it, only intersect with it.
            doc_filter = SearchFilter(any_of={"doc_id": doc_ids}) if doc_ids is not None else None
            effective_filter = merge(doc_filter, search_filter)

            # Reranking needs a broader candidate set than the final top_k
            # to still have top_k left over after re-scoring. Document
            # filtering no longer does: the store now returns results
            # that already satisfy search_filter, not a superset a Python
            # loop used to narrow down afterward -- so there's nothing
            # left to compensate for by over-fetching.
            pool_size = candidate_pool if rerank else top_k

            if method == RetrievalMethod.COSINE:
                results = self._cosine(query, pool_size, effective_filter)
            elif method == RetrievalMethod.MMR:
                results = self._mmr(query, pool_size, mmr_lambda, candidate_pool, effective_filter)
            elif method == RetrievalMethod.BM25:
                results = self._bm25(query, pool_size, effective_filter)
            elif method == RetrievalMethod.HYBRID_RRF:
                results = self._hybrid_rrf(
                    query, pool_size, rrf_k, candidate_pool, effective_filter
                )
            else:
                raise ValueError(f"Unknown retrieval method: {method!r}")

            if rerank:
                # Always runs on precise CHILD text, never parent text --
                # parent chunks can never appear here at all, since
                # VectorStore/KeywordStore.search() exclude is_parent=True
                # chunks natively. Parent context is substituted in
                # afterward, only for the results that actually made the cut.
                #
                # Reorders the WHOLE pool -- does NOT cut to top_k itself.
                # Family collapse right after this needs the full reordered
                # pool: cutting first could leave a stale duplicate sitting
                # in top_k with the current version discarded just outside it.
                results = self._rerank(query, results)

            # The recency tilt re-scores and re-sorts -- sound only when
            # `.score` genuinely reflects the order results are already in.
            # True for cosine/BM25/RRF fusion; NOT true once rerank=True
            # (a cross-encoder never even sees .score, only text) or for
            # MMR (its own code deliberately never rewrites .score -- see
            # _mmr's comment -- since it picks for diversity, not pure
            # relevance). Re-sorting by score in either of those cases
            # would silently undo that method's own judgment, not nudge it.
            # Family collapse has no such problem -- it only ever REMOVES
            # items, so it can't disturb an order it doesn't understand.
            score_reflects_order = method != RetrievalMethod.MMR and not rerank
            results = self._apply_recency_and_collapse(
                results, apply_tilt=score_reflects_order, collapse_families=collapse_families
            )
            results = results[:top_k]

            if resolve_parent_context:
                results = self._resolve_parent_context(results)

            update_span_output(span, _summarize_results(results))
            return results

    def _resolve_parent_context(self, results: list[SearchResult]) -> list[SearchResult]:
        """For each result that's a child chunk (has parent_id set),
        replace its `text` with the PARENT chunk's fuller text -- more
        context for the LLM to generate from -- while every other field
        (chunk_id, source, pages, ...) keeps pointing at the CHILD, so
        citations still resolve to the small, precise chunk that was
        actually matched, not the parent's broader text.

        If two DIFFERENT children of the SAME parent both made it into
        `results` (a real possibility -- both are separately embedded,
        separately ranked), only the higher-ranked one is kept. Without
        this, the LLM would see the same parent section's text twice,
        burning context budget for zero new information."""
        resolved = []
        seen_parent_ids: set[str] = set()
        for result in results:
            if result.parent_id is None:
                resolved.append(result)
                continue
            if result.parent_id in seen_parent_ids:
                continue
            seen_parent_ids.add(result.parent_id)
            parent = self._vector_store.get_by_chunk_id(result.parent_id)
            if parent is None:
                resolved.append(result)
                continue
            resolved.append(result.model_copy(update={"text": parent.text}))
        return resolved

    def _embed(self, query: str) -> EmbeddingVector:
        with traced_span("embed_query", as_type="embedding", input=query, level="DEBUG"):
            return self._embedder.embed([query])[0]

    def _vector_search(
        self, query: str, query_vector: EmbeddingVector, **kwargs: Any
    ) -> list[SearchResult]:
        # search_filter is a pydantic model, not JSON-serializable as-is --
        # dumped to a plain dict for the trace, separately from `kwargs`
        # itself, which is passed to the real store call unchanged.
        trace_metadata = dict(kwargs)
        search_filter = trace_metadata.get("search_filter")
        if search_filter is not None:
            trace_metadata["search_filter"] = search_filter.model_dump()
        with traced_span(
            "vector_search", as_type="span", input=query, metadata=trace_metadata, level="DEBUG"
        ) as span:
            results = self._vector_store.search(query_vector, **kwargs)
            update_span_output(span, _summarize_results(results))
            return results

    def _keyword_search(
        self, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[SearchResult]:
        trace_metadata: dict[str, Any] = {"top_k": top_k}
        if search_filter is not None:
            trace_metadata["search_filter"] = search_filter.model_dump()
        with traced_span(
            "elasticsearch_search",
            as_type="span",
            input=query,
            metadata=trace_metadata,
            level="DEBUG",
        ) as span:
            results = self._keyword_store.search(query, top_k=top_k, search_filter=search_filter)
            update_span_output(span, _summarize_results(results))
            return results

    def _cosine(
        self, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[SearchResult]:
        query_vector = self._embed(query)
        return self._vector_search(query, query_vector, top_k=top_k, search_filter=search_filter)

    def _bm25(
        self, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[SearchResult]:
        return self._keyword_search(query, top_k, search_filter)

    def _mmr(
        self,
        query: str,
        top_k: int,
        mmr_lambda: float,
        candidate_pool: int,
        search_filter: SearchFilter | None = None,
    ) -> list[SearchResult]:
        query_vector = self._embed(query)
        candidates = self._vector_search(
            query,
            query_vector,
            top_k=candidate_pool,
            with_vectors=True,
            search_filter=search_filter,
        )
        if not candidates:
            return []

        # Same gap as RRF fusion: the diversity-vs-relevance trade-off
        # that's the entire point of MMR happened in an untraced Python
        # loop -- a trace showed candidate_pool vector results in, then
        # nothing explaining which ones got picked or why over the
        # others.
        with traced_span(
            "mmr_select",
            as_type="span",
            input=query,
            level="DEBUG",
            metadata={"mmr_lambda": mmr_lambda, "candidates": len(candidates)},
        ) as span:
            selected: list[SearchResult] = []
            mmr_scores: list[float] = []
            remaining = list(candidates)
            while remaining and len(selected) < top_k:
                best = max(remaining, key=lambda c: self._mmr_score(c, selected, mmr_lambda))
                mmr_scores.append(self._mmr_score(best, selected, mmr_lambda))
                selected.append(best)
                remaining.remove(best)
            # Same _summarize_results() shape every other span in this
            # file uses -- see _hybrid_rrf's identical fix. `score` here
            # is already the candidate's raw relevance (MMR never
            # rewrites it); `mmr_score` is the only genuinely new field,
            # the actual relevance-vs-redundancy number that decided the
            # pick, in selection order.
            summaries = _summarize_results(selected)
            for summary, mmr_score in zip(summaries, mmr_scores, strict=True):
                summary["mmr_score"] = mmr_score
            update_span_output(span, summaries)
            return selected

    @staticmethod
    def _mmr_score(
        candidate: SearchResult, selected: list[SearchResult], mmr_lambda: float
    ) -> float:
        assert candidate.vector is not None, "MMR requires candidate vectors (with_vectors=True)"
        relevance = candidate.score
        if not selected:
            return mmr_lambda * relevance
        redundancy = max(
            cosine_similarity(candidate.vector, s.vector) for s in selected if s.vector is not None
        )
        return mmr_lambda * relevance - (1 - mmr_lambda) * redundancy

    def _hybrid_rrf(
        self,
        query: str,
        top_k: int,
        rrf_k: int,
        candidate_pool: int,
        search_filter: SearchFilter | None = None,
    ) -> list[SearchResult]:
        query_vector = self._embed(query)
        vector_results = self._vector_search(
            query, query_vector, top_k=candidate_pool, search_filter=search_filter
        )
        keyword_results = self._keyword_search(query, candidate_pool, search_filter)

        # This computation -- turning candidate_pool-sized vector AND
        # keyword result lists into the final top_k -- was previously
        # invisible: pure Python between two traced searches and the
        # traced rerank/output, with no span of its own. A trace showed
        # 20 vector candidates in, 20 keyword candidates in, then nothing
        # until either a rerank span or the outer retrieve span's own
        # output -- the actual fusion decision (why these five, not those)
        # never appeared anywhere.
        with traced_span(
            "rrf_fuse",
            as_type="span",
            input=query,
            level="DEBUG",
            metadata={
                "rrf_k": rrf_k,
                "vector_candidates": len(vector_results),
                "keyword_candidates": len(keyword_results),
            },
        ) as span:
            # Fused by RANK, not raw score -- a BM25 score and a cosine
            # score aren't measuring the same thing and can't be
            # meaningfully rescaled onto each other, but "ranked #1" means
            # the same thing regardless of which method produced that
            # ranking.
            scores: dict[str, float] = {}
            by_id: dict[str, SearchResult] = {}
            sources: dict[str, list[str]] = {}
            for rank, result in enumerate(vector_results, start=1):
                scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1 / (rrf_k + rank)
                by_id[result.chunk_id] = result
                sources.setdefault(result.chunk_id, []).append("vector")
            for rank, result in enumerate(keyword_results, start=1):
                scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1 / (rrf_k + rank)
                by_id.setdefault(result.chunk_id, result)
                sources.setdefault(result.chunk_id, []).append("keyword")

            ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
            fused = [
                by_id[chunk_id].model_copy(update={"score": scores[chunk_id]})
                for chunk_id in ranked_ids
            ]
            # Same _summarize_results() shape every other span in this
            # file uses (chunk_id, source, score, pages, slides,
            # text_preview) -- a first version of this span built its own
            # thinner shape from scratch and dropped text_preview, so it
            # was the one span in the whole trace where you couldn't
            # actually tell WHICH chunk got fused in, just its id/score.
            # `score` is already the fused score here, via the
            # model_copy() above -- only `found_by` is genuinely new
            # information _summarize_results() has no field for.
            summaries = _summarize_results(fused)
            for summary, chunk_id in zip(summaries, ranked_ids, strict=True):
                # "vector", "keyword", or both -- both is the interesting
                # case: a chunk both methods agreed on.
                summary["found_by"] = sources[chunk_id]
            update_span_output(span, summaries)
            return fused

    def _rerank(self, query: str, candidates: list[SearchResult]) -> list[SearchResult]:
        """Reorders `candidates` by the cross-encoder's own judgment of
        relevance. Does NOT cut to a smaller list -- see the call site for
        why the recency tilt needs the full pool, not just the winners."""
        if self._reranker is None:
            raise ValueError("rerank=True requires a Reranker to be provided to the Retriever.")
        if not candidates:
            return []
        with traced_span(
            "rerank", as_type="span", input=query, metadata={"candidates": len(candidates)}
        ) as span:
            order = self._reranker.rerank(query, [c.text for c in candidates])
            reranked = [candidates[i] for i in order]
            update_span_output(span, _summarize_results(reranked))
            return reranked

    def _apply_recency_and_collapse(
        self, results: list[SearchResult], *, apply_tilt: bool, collapse_families: bool
    ) -> list[SearchResult]:
        """Two adjustments to an already-ranked pool, both about VERSION
        LINEAGE (metadata.py), neither about relevance:

        1. If `apply_tilt` (see the call site for when it's sound), a
           small, bounded, multiplicative recency boost -- a tiebreaker
           between otherwise-close candidates, never strong enough to
           promote a weakly relevant recent result over a strongly
           relevant old one (see Settings.recency_tilt_weight).
        2. If `collapse_families`, collapsing multiple results from the
           SAME document family (metadata.DocumentMetadata.doc_family_id)
           down to the highest-version one. This is not just a
           superseded/current-only search's problem -- two documents in
           one family can both be "current" (an undone replacement, or two
           uploads with no supersedes_doc_id between them), and without
           this the model would see the same section twice under two
           different sources. A pure filter -- it only ever removes items,
           so it's safe on ANY method's output, including one
           apply_tilt=False left alone. Callers that deliberately WANT
           every version (ScopedRetriever's include_superseded -- see
           retrieval/scoped.py) pass collapse_families=False: collapsing
           there would silently defeat the one thing that flag exists to
           show, keeping only the newest version even when the caller
           explicitly asked to see history.

        Runs on the WHOLE pool, before the top_k cut -- see retrieve()'s
        call site for why order matters here."""
        if not results:
            return results

        if apply_tilt:
            results = [
                result.model_copy(
                    update={"score": result.score * (1 + self._recency_boost(result))}
                )
                for result in results
            ]
            results.sort(key=lambda r: r.score, reverse=True)

        if not collapse_families:
            return results

        # Grouped by doc_family_id ONLY -- never falls back to doc_id. Two
        # chunks that share a doc_id are two PASSAGES of the same document
        # (different pages/sections), not duplicates of each other; nothing
        # about them being from one document says one should be dropped.
        # A chunk with no family tag is left alone entirely, the same
        # "no signal, no penalty" rule the recency tilt uses -- it is never
        # compared against anything, not even another untagged chunk.
        highest_version_in_family: dict[str, int] = {}
        for result in results:
            if result.doc_family_id is not None:
                highest_version_in_family[result.doc_family_id] = max(
                    highest_version_in_family.get(result.doc_family_id, 0), result.version
                )

        return [
            result
            for result in results
            if result.doc_family_id is None
            or result.version == highest_version_in_family[result.doc_family_id]
        ]

    def _recency_boost(self, result: SearchResult) -> float:
        """0 for a result with no effective_from (neutral -- never a
        penalty for lacking a date), decaying exponentially with age
        otherwise, scaled by recency_tilt_weight so the maximum possible
        boost (a result dated today) is exactly that weight."""
        if not result.effective_from or self._recency_tilt_weight <= 0:
            return 0.0
        try:
            effective = date.fromisoformat(result.effective_from[:10])
        except ValueError:
            return 0.0
        age_days = (datetime.now(UTC).date() - effective).days
        if age_days < 0:
            age_days = 0  # a future effective_from is "as recent as it gets", not extrapolated
        decay = math.exp(-age_days / self._recency_half_life_days)
        return self._recency_tilt_weight * decay
