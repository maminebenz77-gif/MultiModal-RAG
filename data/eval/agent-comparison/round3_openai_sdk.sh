#!/bin/zsh
# Design D (OpenAI Agents SDK), once on the 24 unseen questions, set up like
# Pydantic AI's final run (B4): gpt-4.1 everywhere, B3 switches + the three fixes.
cd /Users/mohamedaminebenzouari/Documents/Work/MultiModal-Rag
B3=strict_validator,image_tool,table_tool,clarify_first
FIX=hint_to_validator,focused_escalation,answer_after_hint
export LLM_MODEL=gpt-4.1 VISION_MODEL=gpt-4.1
caffeinate -i uv run python -m multimodal_rag.evaluation.agent_comparison.tune \
  --design openai_sdk --name R3-D1-held-out --split held_out --repeats 1 --enh $B3,$FIX \
  --note "OpenAI Agents SDK, set up like B4 (gpt-4.1, B3 switches + the three fixes), unseen dossiers."
