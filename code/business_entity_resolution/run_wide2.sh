#!/usr/bin/env bash
# Faster second half of run_wide.sh: takes over after candidate generation
# (the still-running process CANDS_PID), then overlaps work that the
# large-memory VM can hold at once:
#   train feature parts (4 in parallel) -> stage-1 fit || test feature parts
#   -> stage-2 fit -> tune || predict -> validate
set -u
CANDS_PID=$1
ROOT=~/ml_amazon
SRC=$ROOT/code/business_entity_resolution/src
PY=~/venv/bin/python
export ER_WORK=~/work ER_WIDE=1 ER_WORKERS=28 ER_DEVICE=cpu PYTHONIOENCODING=utf-8
WORK=$ER_WORK
LOG=$WORK/log_wide.txt
ERR=$WORK/log_wide_err.txt
cd "$SRC"
log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
fail() { log "FAILED $1"; exit 1; }
part() { $PY -u -c "from build_features import run, truth_pairs
t = truth_pairs() if '$1' == 'train' else None
run('$1', '$2', '$3', t)" >> "$LOG" 2>> "$ERR"; }

log "fast launcher: waiting for candidate generation (pid $CANDS_PID)"
while kill -0 "$CANDS_PID" 2>/dev/null; do sleep 15; done
n=$(grep -c "union pairs" "$LOG")
[ "$n" -ge 10 ] || fail "cands (only $n of 10 parts)"
touch "$WORK/wide_cands.done"; log "DONE cands"

log "START feats_train (4 parallel)"
pids=()
for p in "India s2" "India s3" "US s2" "US s3"; do set -- $p; part train "$1" "$2" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || fail feats_train; done
log "DONE feats_train"

log "START fit1 || feats_test"
$PY -u train_model.py fit1 >> "$LOG" 2>> "$ERR" & fit1=$!
tpids=()
for p in "India s2" "India s3" "US s2" "US s3" "France s2" "France s3"; do
  set -- $p; part test "$1" "$2" & tpids+=($!)
  if [ ${#tpids[@]} -ge 3 ]; then wait "${tpids[0]}" || fail feats_test; tpids=("${tpids[@]:1}"); fi
done
for p in "${tpids[@]}"; do wait "$p" || fail feats_test; done
log "DONE feats_test"
wait $fit1 || fail fit1
log "DONE fit1"

log "START fit2"
$PY -u train_model.py fit2 >> "$LOG" 2>> "$ERR" || fail fit2
log "DONE fit2"

log "START tune || predict"
$PY -u train_model.py tune >> "$LOG" 2>> "$ERR" & tune=$!
$PY -u predict_test.py >> "$LOG" 2>> "$ERR" & pred=$!
wait $tune || fail tune
wait $pred || fail predict
log "DONE tune, predict"
$PY -u "$ROOT/utils/validate_submission.py" --matching "$ROOT/output/matching_results.tsv" \
  --candidate "$ROOT/output/candidate_pairs.tsv" --test-dir "$ROOT/dataset/test" >> "$LOG" 2>> "$ERR" || fail validate
log "WIDE RUN COMPLETE"
