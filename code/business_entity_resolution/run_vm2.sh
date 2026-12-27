#!/usr/bin/env bash
# GPU VM: model training and prediction on features shipped from the CPU VM.
set -u
ROOT=~/ml_amazon; SRC=$ROOT/code/business_entity_resolution/src; PY=~/venv/bin/python
export ER_WORK=~/work ER_WIDE=1 ER_DEVICE=cuda PYTHONIOENCODING=utf-8
WORK=$ER_WORK; LOG=$WORK/log_gpu.txt; ERR=$WORK/log_gpu_err.txt
cd "$SRC"
log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
fail() { log "FAILED $1"; exit 1; }
run() { local n=$1; shift; log "START $n"; "$@" >> "$LOG" 2>> "$ERR" || fail "$n"; log "DONE $n"; }

log "gpu launcher: waiting for train features"
until [ -f "$WORK/READY_train" ]; do sleep 15; done
run fit1 $PY -u train_model.py fit1
run fit2 $PY -u train_model.py fit2
log "waiting for test features"
until [ -f "$WORK/READY_test" ]; do sleep 15; done
log "START tune || predict"
$PY -u train_model.py tune >> "$LOG" 2>> "$ERR" & t=$!
$PY -u predict_test.py >> "$LOG" 2>> "$ERR" & p=$!
wait $t || fail tune; wait $p || fail predict
log "DONE tune, predict"
run validate $PY -u "$ROOT/utils/validate_submission.py" --matching "$ROOT/output/matching_results.tsv" \
  --candidate "$ROOT/output/candidate_pairs.tsv" --test-dir "$ROOT/dataset/test"
log "GPU RUN COMPLETE"
