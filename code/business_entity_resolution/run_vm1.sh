#!/usr/bin/env bash
# CPU VM: candidate generation (already running as CANDS_PID) -> feature parts,
# shipped to the GPU VM (GPU_HOST) as soon as each split is ready.
set -u
CANDS_PID=$1; GPU_HOST=ml@10.128.0.3
SRC=~/ml_amazon/code/business_entity_resolution/src; PY=~/venv/bin/python
export ER_WORK=~/work ER_WIDE=1 ER_WORKERS=28 ER_DEVICE=cpu PYTHONIOENCODING=utf-8
WORK=$ER_WORK; LOG=$WORK/log_wide.txt; ERR=$WORK/log_wide_err.txt
cd "$SRC"
log() { echo "$(date +%H:%M:%S) $*" >> "$LOG"; }
fail() { log "FAILED $1"; exit 1; }
part() { $PY -u -c "from build_features import run, truth_pairs
t = truth_pairs() if '$1' == 'train' else None
run('$1', '$2', '$3', t)" >> "$LOG" 2>> "$ERR"; }
ship() { rsync -a "$WORK"/feats/"$1"_* "$GPU_HOST":work/feats/ && ssh "$GPU_HOST" "touch ~/work/READY_$1" || fail "ship $1"; log "shipped $1 features to GPU VM"; }

log "vm1 launcher: waiting for candidate generation (pid $CANDS_PID)"
while kill -0 "$CANDS_PID" 2>/dev/null; do sleep 15; done
n=$(grep -c "union pairs" "$LOG"); [ "$n" -ge 10 ] || fail "cands (only $n of 10 parts)"
log "DONE cands"; ssh "$GPU_HOST" "mkdir -p ~/work/feats"
log "START feats_train"
pids=(); for p in "India s2" "India s3" "US s2" "US s3"; do set -- $p; part train "$1" "$2" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || fail feats_train; done
log "DONE feats_train"; ship train
log "START feats_test"
pids=(); for p in "India s2" "India s3" "US s2" "US s3" "France s2" "France s3"; do set -- $p; part test "$1" "$2" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || fail feats_test; done
log "DONE feats_test"; ship test
log "VM1 COMPLETE"
