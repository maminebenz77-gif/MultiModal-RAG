"""Answerability audit: checks the INDEX, not the generator, before any agent
runs.

Three checks per question, against the chunk text actually stored in
Elasticsearch after ingestion:
1. every key fact appears in at least one chunk of the question's sources
   -- if the vision model misread a scanned certificate, or a PDF table
   came out garbled, the question is impossible for every variant and must
   be fixed, not silently scored as a shared failure;
2. for a "no answer" question, none of its absent_terms appear anywhere in
   the dossier's task documents -- otherwise it HAS an answer;
3. for a question whose answer is hidden in one specific format, the fact
   is found in a chunk from a file of that format (a weaker check, reported
   as a warning, since a value may legitimately also appear elsewhere).

Any failure of check 1 or 2 stops the comparison before it spends money.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePath

from ...docgen.stack import DocgenStack
from ...stores.filters import SearchFilter
from .corpus_setup import tag_for
from .dataset.spec import ALL_DOSSIERS
from .facts import contains_fact, normalize

_FORMAT_MARKERS = {
    "image": "_scan.docx",
    "xlsx": ".xlsx",
    "pptx": ".pptx",
    "docx": "_Declaration.docx",
    "pdf_table": ".pdf",
    "pdf_prose": ".pdf",
}


@dataclass
class AuditReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_facts: int = 0
    checked_absences: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _chunks(stack: DocgenStack, tag: str) -> list[tuple[str, str]]:
    rows = stack.keyword_store.scan_chunks(SearchFilter(any_of={"tags": [tag]}), ["text", "source"])
    return [(PurePath(r["source"]).name, r.get("text") or "") for r in rows]


def run_audit(stack: DocgenStack, only: Sequence[tuple[str, str]] | None = None) -> AuditReport:
    report = AuditReport()
    cache: dict[str, list[tuple[str, str]]] = {}

    def chunks_for(tag: str) -> list[tuple[str, str]]:
        if tag not in cache:
            cache[tag] = _chunks(stack, tag)
        return cache[tag]

    for dossier in ALL_DOSSIERS:
        if only is not None and (dossier.field, dossier.folder) not in only:
            continue
        task = chunks_for(tag_for(dossier.field, dossier.folder))
        reference = chunks_for(tag_for(dossier.field, "reference"))
        if not task:
            report.errors.append(f"{dossier.field}/{dossier.folder}: no chunks indexed at all")
            continue
        for q in dossier.questions:
            pool = task + (reference if "reference_kb" in q.sources_required else [])
            for fact in q.key_facts:
                report.checked_facts += 1
                # A derived fact (a unit conversion) is checked via its source value.
                literal = q.derived_from.get(fact, fact)
                hits = [name for name, text in pool if contains_fact(text, literal)]
                if not hits:
                    report.errors.append(
                        f"{q.id}: key fact {fact!r} not found in any indexed chunk of its sources"
                    )
                    continue
                marker = _FORMAT_MARKERS.get(q.hidden_in)
                if marker and not any(marker in name for name in hits):
                    report.warnings.append(
                        f"{q.id}: {fact!r} found, but not in a {q.hidden_in} "
                        f"file (found in: {sorted(set(hits))[:3]})"
                    )
            for term in q.absent_terms:
                report.checked_absences += 1
                found = [name for name, text in task if normalize(term) in normalize(text)]
                if found:
                    report.errors.append(
                        f"{q.id}: 'no answer' term {term!r} IS present in {sorted(set(found))[:3]}"
                    )
    return report
