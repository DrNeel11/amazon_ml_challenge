#!/usr/bin/env bash
# Full pipeline on a large-memory Linux VM (GCP n2-highmem-32): wide
# retrieval (ER_WIDE=1), CPU XGBoost, feature parts built in parallel.
# Resumable: each finished step leaves $WORK/wide_<step>.done.
set -u
ROOT=~/ml_amazon
SRC=$ROOT/code/business_entity_resolution/src
PY=~/venv/bin/python
export ER_WORK=~/work ER_WIDE=1 ER_WORKERS=28 ER_DEVICE=cpu PYTHONIOENCODING=utf-8
WORK=$ER_WORK
LOG=$WORK/log_wide.txt
cd "$SRC"

log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
step() {
  local name=$1; shift
  if [ -f "$WORK/wide_$name.done" ]; then log "skip $name (done)"; return; fi
  log "START $name"
  if "$@" >> "$LOG" 2>> "$WORK/log_wide_err.txt"; then
    touch "$WORK/wide_$name.done"; log "DONE $name"
  else
    log "FAILED $name"; exit 1
  fi
}
feats() {
  # 10 independent (split, country, source) parts, 5 at a time
  local pids=() rc=0
  for part in "train India s2" "train India s3" "train US s2" "train US s3" "test India s2" \
              "test India s3" "test US s2" "test US s3" "test France s2" "test France s3"; do
    set -- $part
    $PY -u -c "from build_features import run, truth_pairs
t = truth_pairs() if '$1' == 'train' else None
run('$1', '$2', '$3', t)" &
    pids+=($!)
    if [ ${#pids[@]} -ge 5 ]; then wait "${pids[0]}" || rc=1; pids=("${pids[@]:1}"); fi
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

log "wide run started"
step preprocess $PY -u preprocess.py
step cands      $PY -u tfidf_candidates.py train test
step feats      feats
step fit1       $PY -u train_model.py fit1
step fit2       $PY -u train_model.py fit2
step tune       $PY -u train_model.py tune
step predict    $PY -u predict_test.py
step validate   $PY -u "$ROOT/utils/validate_submission.py" --matching "$ROOT/output/matching_results.tsv" \
                  --candidate "$ROOT/output/candidate_pairs.tsv" --test-dir "$ROOT/dataset/test"
log "WIDE RUN COMPLETE"
