#!/bin/zsh
# Two cheap checks on the recommended LangGraph setup, after round3_final.sh (~$2 at list price).
# Same skip-if-logged and keep-awake behaviour as round3_final.sh.
cd /Users/mohamedaminebenzouari/Documents/Work/MultiModal-Rag
T=multimodal_rag.evaluation.agent_comparison.tune
LOG=data/eval/agent-comparison/results/evolution/log.json
A10=strict_validator,multi_search,doubt_not_found,image_tool,table_tool,explore_retries,clarify_first
FIX=hint_to_validator,focused_escalation,answer_after_hint
FINAL=(--design langgraph --repeats 1 --enh $A10,$FIX --strong-model gpt-4.1 --strong-steps plan,write)
export LLM_TEMPERATURE=0

done_already() {
  python3 -c "import json,sys; sys.exit(0 if any(e['name']=='$1' for e in json.load(open('$LOG'))) else 1)"
}
run() {
  local name=$1; shift
  if done_already $name; then echo "== $name: already logged, skipped"; return 0; fi
  echo "== $name: starting $(date +%H:%M)"
  caffeinate -i uv run python -m $T --name $name "$@" || { echo "== $name: FAILED"; exit 1; }
  echo "== $name: done $(date +%H:%M)"
}

# 1-2. Passes 2 and 3 of the final setup on the unseen dossiers, so its score is not one pass.
run R3-L-final-held-out-p2 $FINAL --split held_out --against R3-L-final-held-out \
  --note "Pass 2 of the final LangGraph setup, unseen dossiers."
run R3-L-final-held-out-p3 $FINAL --split held_out --against R3-L-final-held-out \
  --note "Pass 3 of the final LangGraph setup, unseen dossiers."

# 3. Same setup on the tuning dossiers: L5 plus only the keep-the-doubt-note code fix,
# which is where confidently wrong answers had risen to 5 of 36.
run R3-L6-keep-doubt-note $FINAL --split dev --against R3-L5-answer-after-hint \
  --note "L5 plus the fix that keeps the doubt note through harmonize."

echo "== all extra runs logged"
