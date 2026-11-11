"""inspect_corpus and doc_ids narrowing against a REAL Elasticsearch index --
scan_chunks' query and the doc_id/tag filter composition are backend
behaviour that an in-memory fake can't vouch for."""

import shutil
from pathlib import Path

from multimodal_rag.docgen.ingest import ingest_folder
from multimodal_rag.docgen.sources import SourceSpec
from multimodal_rag.docgen.stack import DocgenStack
from multimodal_rag.docgen.tools import DocgenTools

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"


def test_outline_and_doc_ids_scoping_on_a_real_index(stack: DocgenStack, tmp_path: Path) -> None:
    folder = tmp_path / "task"
    folder.mkdir()
    shutil.copy(SAMPLES_DIR / "sample.md", folder / "a.md")
    (folder / "b.md").write_text("# Other notes\n\nThe hosted API latency was never measured.\n")
    ingest_folder(folder, "docgen:task:corpus", "public", stack)
    source = SourceSpec(role="task_docs", tag="docgen:task:corpus", required=True)
    tools = DocgenTools(stack.retriever, stack.keyword_store)

    outlines = tools.outline(source)
    assert sorted(o.filename for o in outlines) == ["a.md", "b.md"]
    assert any("Other notes" in h for o in outlines for h in o.headings)

    b_id = next(o.doc_id for o in outlines if o.filename == "b.md")
    outcome = tools.search("hosted API latency", source, doc_ids=[b_id])

    assert outcome.chunks
    assert {c.chunk.doc_id for c in outcome.chunks} == {b_id}
