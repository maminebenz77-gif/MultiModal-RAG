#!/bin/zsh
# The runs left when the OpenAI credits ran out, in order of importance. One pass each.
# About $15 at list price in total. One run at a time (Elasticsearch has a 512 MB heap).
cd /Users/mohamedaminebenzouari/Documents/Work/MultiModal-Rag
T=multimodal_rag.evaluation.agent_comparison.tune
A10=strict_validator,multi_search,doubt_not_found,image_tool,table_tool,explore_retries,clarify_first
B3=strict_validator,image_tool,table_tool,clarify_first
FIX=hint_to_validator,focused_escalation,answer_after_hint

# 1. The recommended LangGraph configuration on the unseen dossiers (with the doubt-note fix).
LLM_TEMPERATURE=0 uv run python -m $T --design langgraph --split held_out --repeats 1 \
  --name R3-L-final-held-out --enh $A10,$FIX --strong-model gpt-4.1 --strong-steps plan,write \
  --against R3-A10-gpt41-held-out \
  --note "Final LangGraph: gpt-4.1 plans and writes, three round-3c fixes, doubt note kept through harmonize." || exit 1

export LLM_MODEL=gpt-4.1 VISION_MODEL=gpt-4.1
# 2. The hybrid on the tuning dossiers, before and after the three fixes.
uv run python -m $T --design hybrid --split dev --repeats 1 --name R3-C-gpt41 --enh $B3 \
  --against C3b-clarify-fixed --note "C3b unchanged on gpt-4.1: the reference for the next step." || exit 1
uv run python -m $T --design hybrid --split dev --repeats 1 --name R3-C4-hint-focused-keep --enh $B3,$FIX \
  --against R3-C-gpt41 --note "C3b plus the three round-3c fixes." || exit 1

# 3. Pydantic AI with the three fixes on the unseen dossiers.
uv run python -m $T --design pydantic --split held_out --repeats 1 --name R3-B4-held-out --enh $B3,$FIX \
  --against R3-B3-gpt41-held-out --note "B3 plus the three round-3c fixes, unseen dossiers."
