"""Three-way comparison of docgen's per-question answering:

- A, "langgraph":  docgen/graph.py, the original state machine.
- B, "pydantic":   docgen/pydantic_agent.py, an orchestrator agent with
                   per-question sub-agents, no graph at all.
- C, "hybrid":     docgen/hybrid_graph.py, A's exact graph with every
                   LLM node replaced by one of the shared agents in
                   docgen/agents/.

`dataset/` builds the synthetic aero fuel/oil corpus and its questions
(ground truth is computed by the same code that writes the files, so it
can't drift from them); `run.py` is the harness that runs all three and
prints the comparison table.
"""
