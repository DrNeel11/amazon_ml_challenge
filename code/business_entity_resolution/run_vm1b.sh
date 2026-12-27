#!/usr/bin/env bash
# CPU VM (revised): finish TRAIN candidate generation only (the running
# process also would do test; the GPU VM does test in parallel instead),
# then train features, shipped to the GPU VM.
set -u
CANDS_PID=$1; GPU_HOST=ml@10.128.0.3
SRC=~/ml_amazon/code/business_entity_resolution/src; PY=~/venv/bin/python
export ER_WORK=~/work ER_WIDE=1 ER_WORKERS=28 ER_DEVICE=cpu PYTHONIOENCODING=utf-8
WORK=$ER_WORK; LOG=$WORK/log_wide.txt; ERR=$WORK/log_wide_err.txt
cd "$SRC"
log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
fail() { log "FAILED $1"; exit 1; }
part() { $PY -u -c "from build_features import run, truth_pairs
run('$1', '$2', '$3', truth_pairs())" >> "$LOG" 2>> "$ERR"; }

log "vm1b: waiting for train/US/s3 candidates"
until grep -q "train/US/s3\] union pairs" "$LOG"; do sleep 10; done
pkill -f "tfidf_candidates.py train test"; sleep 5; pkill -9 -f "tfidf_candidates.py train test"
log "DONE cands_train (test candidates are generated on the GPU VM)"
log "START feats_train"
pids=(); for p in "India s2" "India s3" "US s2" "US s3"; do set -- $p; part train "$1" "$2" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || fail feats_train; done
log "DONE feats_train"
ssh "$GPU_HOST" "mkdir -p ~/work/feats" && rsync -a "$WORK"/feats/train_* "$GPU_HOST":work/feats/ && ssh "$GPU_HOST" "touch ~/work/READY_train" || fail ship
log "shipped train features; VM1 COMPLETE"
