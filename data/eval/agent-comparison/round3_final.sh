#!/bin/zsh
# The final round-3 runs, cut down to fit about $10: each design's final setup on the
# same 24 unseen (held-out) questions, one pass each, most important first.
# Replaces round3_remaining.sh: its two hybrid runs on the tuning dossiers (~$10 at
# list price) were tuning evidence, not needed to choose a design, so they are dropped.
#
# Safe to stop and start again: a run already in log.json is skipped, so after a
# shutdown just run this script again. A run cut off halfway restarts from scratch.
# caffeinate keeps the Mac awake while it runs. One run at a time (512 MB ES heap).
cd /Users/mohamedaminebenzouari/Documents/Work/MultiModal-Rag
T=multimodal_rag.evaluation.agent_comparison.tune
LOG=data/eval/agent-comparison/results/evolution/log.json
A10=strict_validator,multi_search,doubt_not_found,image_tool,table_tool,explore_retries,clarify_first
B3=strict_validator,image_tool,table_tool,clarify_first
FIX=hint_to_validator,focused_escalation,answer_after_hint

done_already() {
  python3 -c "import json,sys; sys.exit(0 if any(e['name']=='$1' for e in json.load(open('$LOG'))) else 1)"
}

run() {  # run <name> <args...>
  local name=$1; shift
  if done_already $name; then echo "== $name: already logged, skipped"; return 0; fi
  echo "== $name: starting $(date +%H:%M)"
  caffeinate -i uv run python -m $T --name $name "$@" || { echo "== $name: FAILED"; exit 1; }
  echo "== $name: done $(date +%H:%M)"
}

# 1. LangGraph, the recommended setup: gpt-4.1 plans and writes, gpt-4o-mini elsewhere.
# Temperature 0 as in its reference run; exported because a prefix assignment may not
# reach the process a shell function starts.
export LLM_TEMPERATURE=0
run R3-L-final-held-out --design langgraph --split held_out --repeats 1 \
  --enh $A10,$FIX --strong-model gpt-4.1 --strong-steps plan,write --against R3-A10-gpt41-held-out \
  --note "Final LangGraph: gpt-4.1 plans and writes, three round-3c fixes, doubt note kept through harmonize."
unset LLM_TEMPERATURE

export LLM_MODEL=gpt-4.1 VISION_MODEL=gpt-4.1
# 2. Hybrid with the fixes: best unseen-dossier score so far, never run with the fixes.
run R3-C4-held-out --design hybrid --split held_out --repeats 1 --enh $B3,$FIX \
  --against R3-C3b-gpt41-held-out --note "Hybrid C3b plus the three round-3c fixes, unseen dossiers."

# 3. Pydantic AI with the fixes (already measured on the tuning dossiers: no clear effect).
run R3-B4-held-out --design pydantic --split held_out --repeats 1 --enh $B3,$FIX \
  --against R3-B3-gpt41-held-out --note "B3 plus the three round-3c fixes, unseen dossiers."

echo "== all final runs logged"
