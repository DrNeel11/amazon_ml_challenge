#!/usr/bin/env bash
# GPU VM (revised): TEST candidate generation + test features on its own CPUs
# (in parallel with the CPU VM's train side), then GPU training on the train
# features shipped from the CPU VM, then tune || predict.
set -u
ROOT=~/ml_amazon; SRC=$ROOT/code/business_entity_resolution/src; PY=~/venv/bin/python
export ER_WORK=~/work ER_WIDE=1 ER_WORKERS=28 ER_DEVICE=cuda PYTHONIOENCODING=utf-8
WORK=$ER_WORK; LOG=$WORK/log_gpu.txt; ERR=$WORK/log_gpu_err.txt
cd "$SRC"
log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
fail() { log "FAILED $1"; exit 1; }
part() { $PY -u -c "from build_features import run
run('test', '$1', '$2')" >> "$LOG" 2>> "$ERR"; }

log "START cands_test"
$PY -u tfidf_candidates.py test >> "$LOG" 2>> "$ERR" || fail cands_test
log "DONE cands_test"
log "START feats_test (background, 3 at a time)"
(
  pids=()
  for p in "India s2" "India s3" "US s2" "US s3" "France s2" "France s3"; do
    set -- $p; part "$1" "$2" & pids+=($!)
    if [ ${#pids[@]} -ge 3 ]; then wait "${pids[0]}" || exit 1; pids=("${pids[@]:1}"); fi
  done
  for p in "${pids[@]}"; do wait "$p" || exit 1; done
) & feats=$!
log "waiting for train features from CPU VM"
until [ -f "$WORK/READY_train" ]; do sleep 15; done
log "START fit1"; $PY -u train_model.py fit1 >> "$LOG" 2>> "$ERR" || fail fit1; log "DONE fit1"
log "START fit2"; $PY -u train_model.py fit2 >> "$LOG" 2>> "$ERR" || fail fit2; log "DONE fit2"
wait $feats || fail feats_test
log "DONE feats_test"
log "START tune || predict"
$PY -u train_model.py tune >> "$LOG" 2>> "$ERR" & t=$!
$PY -u predict_test.py >> "$LOG" 2>> "$ERR" & p=$!
wait $t || fail tune; wait $p || fail predict
log "DONE tune, predict"
$PY -u "$ROOT/utils/validate_submission.py" --matching "$ROOT/output/matching_results.tsv" \
  --candidate "$ROOT/output/candidate_pairs.tsv" --test-dir "$ROOT/dataset/test" >> "$LOG" 2>> "$ERR" || fail validate
log "GPU RUN COMPLETE"
