#!/bin/zsh
# Design D (OpenAI Agents SDK), once on the 24 unseen questions, an exact copy of
# Pydantic AI's final run (B4). R3-D1-held-out (commit e86a71c) was the lighter first version.
cd /Users/mohamedaminebenzouari/Documents/Work/MultiModal-Rag
B3=strict_validator,image_tool,table_tool,clarify_first
FIX=hint_to_validator,focused_escalation,answer_after_hint
export LLM_MODEL=gpt-4.1 VISION_MODEL=gpt-4.1
caffeinate -i uv run python -m multimodal_rag.evaluation.agent_comparison.tune \
  --design openai_sdk --name ${RUN:-R3-D2-held-out} --split held_out --repeats 1 --enh $B3,$FIX \
  --note "${NOTE:-Exact copy of B4 on the OpenAI Agents SDK: orchestrator, final_result tool, two system messages, same retry texts.}"
