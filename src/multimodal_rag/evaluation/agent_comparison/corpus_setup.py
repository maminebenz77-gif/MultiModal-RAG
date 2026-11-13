"""Ingests the 12 folders once into one persistent collection, shared by all
three variants and every repeat.

Shared and persistent on purpose: ingestion (PDF layout parsing, a vision
call per scanned image, thousands of embeddings) is identical for every
variant, so redoing it per variant would cost time and money without
changing anything being compared. Re-running is cheap -- ingest_folder
skips a byte-identical file it has already seen.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...docgen.ingest import ingest_folder
from ...docgen.sources import SourceSpec
from ...docgen.stack import DocgenStack, build_stack
from .dataset.spec import ALL_DOSSIERS

DATA_ROOT = Path(__file__).resolve().parents[4] / "data" / "eval" / "agent-comparison"
CACHE_DIR = DATA_ROOT / ".cache"
COLLECTION = "docgen_agent_comparison"


def tag_for(field: str, folder: str) -> str:
    return f"agent-comparison:{field}:{folder}"


def build_comparison_stack() -> DocgenStack:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return build_stack(collection_name=COLLECTION, db_path=CACHE_DIR / "catalogue.db")


def ingest_all(
    stack: DocgenStack, log: bool = True, only: Sequence[tuple[str, str]] | None = None
) -> None:
    """`only`: (field, dossier folder) pairs -- those dossiers plus their
    field's reference folder. None means all 12 folders."""
    dossiers = only or [(d.field, d.folder) for d in ALL_DOSSIERS]
    folders = sorted({(f, "reference") for f, _ in dossiers} | set(dossiers))
    for field, folder in folders:
        summary = ingest_folder(DATA_ROOT / field / folder, tag_for(field, folder), "public", stack)
        if log:
            statuses = [r.status for r in summary.results]
            print(
                f"  ingested {field}/{folder}: {len(statuses)} files "
                f"({statuses.count('already_ingested')} already present)",
                flush=True,
            )


def sources_for(field: str, folder: str) -> list[SourceSpec]:
    return [
        SourceSpec(role="task_docs", tag=tag_for(field, folder), required=True),
        SourceSpec(role="reference_kb", tag=tag_for(field, "reference"), required=False),
    ]
