# Agent comparison dataset: aero fuel and turbine oil

A synthetic, fully fictional corpus used to compare three ways of building docgen's answering workflow:

- **A: LangGraph.** `docgen/graph.py`
- **B: Pydantic AI only.** `docgen/pydantic_agent.py`
- **C: Hybrid.** `docgen/hybrid_graph.py`

Nothing here is real. The "Varden TF-90" engine, the VAE-FS-201 and VAE-LS-305 specifications, every supplier and every batch are invented. Values have realistic ranges for jet fuel and 5 cSt turbine oil, so a model can't answer from memory.

## Layout: 12 folders

```
fuel/reference/      the validated fuel specification (Rev D, plus superseded Rev C), additive register (~600 rows),
                     Annex B variant limits (a scanned image only), fuel-system summary deck
fuel/dossier-1..5/   one supplier batch each
oil/reference/       the validated turbine-oil specification (Rev C, plus superseded Rev B), condition-monitoring
                     limits workbook (288 rows), approved-oils list (a scanned image only), lubrication briefing deck
oil/dossier-1..5/    one supplier oil lot each
comparison_qa.json   60 questions, 6 per dossier
```

Each dossier has five files:

- a 15–22 page qualification report (PDF) with the results table deep inside
- a supplier declaration (DOCX)
- a review deck (PPTX)
- a scanned laboratory certificate (an image inside a DOCX)
- a 2,700–4,000-row sampling or oil-analysis log (XLSX)

Some values exist in exactly one of those places.

## Questions

Each dossier has two *clear* questions and one each of *ambiguous*, *no answer*, *complex* and *needs human*. `spec.py`'s module docstring defines each category. Every question carries:

- an expert answer
- **key facts**: exact values that the answer must contain, checked by code
- where the answer is hidden
- the hint a simulated human gives if the agent asks for help

## Rebuilding

The files and the answer key come from the same source,
`src/multimodal_rag/evaluation/agent_comparison/dataset/spec.py`, so they can't disagree.

```
uv run python -m multimodal_rag.evaluation.agent_comparison.dataset.build --qa-only   # questions only
uv run python -m multimodal_rag.evaluation.agent_comparison.dataset.build --force     # every file
```

`--force` changes every file's bytes, because Office files embed save timestamps. The next comparison run then re-ingests everything, which takes about an hour.

## Running the comparison

```
uv run python -m multimodal_rag.evaluation.agent_comparison.run --repeats 3
```

The run does these steps in order:

1. Ingests into the `docgen_agent_comparison` collection. This is idempotent.
2. Runs the answerability audit, and stops if any key fact is missing from the index.
3. Runs all three variants per dossier.
4. Scores them with a gpt-4o judge, outside the cost window.
5. Writes `results/<timestamp>/report.md`.

Raw per-run records are saved as they finish, so an interrupted run resumes where it stopped.
