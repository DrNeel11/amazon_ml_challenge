#!/usr/bin/env bash
# End-to-end reproduction of the final submission (Linux, 1 NVIDIA GPU with
# >= 24 GB, >= 128 GB RAM; about 10 hours on a g2-standard-32 / L4).
#   ER_WORK   intermediate data directory (tens of GB)
set -eu
cd "$(dirname "$0")/src"
export ER_WORK=${ER_WORK:-$HOME/work} ER_WIDE=1 ER_DEVICE=cuda PYTHONIOENCODING=utf-8
PY=${PY:-python}

# 1. text normalization (dictionary pass for native-script names, then the real pass)
$PY -u preprocess.py && $PY -u build_translit_dict.py && $PY -u preprocess.py
$PY -u fr_patch.py                       # France region/departement + dotted legal forms (test)

# 2. candidate generation: TF-IDF top-K over 4 views, forward + reverse
$PY -u tfidf_candidates.py train test

# 3. record-level "real corrupted copy" text model (feature rec_copy)
$PY -u copy_model.py

# 4. pair features
for part in "train India s2" "train India s3" "train US s2" "train US s3" \
            "test India s2" "test India s3" "test US s2" "test US s3" "test France s2" "test France s3"; do
  set -- $part
  $PY -u -c "from build_features import run, truth_pairs
run('$1', '$2', '$3', truth_pairs() if '$1' == 'train' else None)"
done

# 5. stage 1 (2 entity folds) and stage 2 (sibling/rival aware), validation caches
$PY -u train_model.py fit1
$PY -u train_model.py fit2
$PY -u train_model.py tune

# 6. two XLM-RoBERTa cross-encoders, cross-fitted: xl on CE fold 0, xl1 on CE fold 1.
#    Each scores the stage-2 pool rows it did not train on (plus validation).
XL="CE_BASE=FacebookAI/xlm-roberta-base CE_LR=2e-5"
env $XL CE_NAME=xl  CE_TRAIN_FOLD=0 $PY -u cross_encoder.py train
env $XL CE_NAME=xl                  $PY -u cross_encoder.py score_pool
env $XL CE_NAME=xl1 CE_TRAIN_FOLD=1 $PY -u cross_encoder.py train
env $XL CE_NAME=xl1 CE_SKIP_FOLD=1  $PY -u cross_encoder.py score_pool

# 7. final stage 2 on ALL train entities with the out-of-fold XLM-R score "xo":
#    depth 10 (France) and depth 12 / 3000 trees (India, US)
XF_ONLY=ALL $PY -u exp_xfit.py eval            # -> $ER_WORK/stage2_xo.json
XF_ONLY=ALL ER_DEPTH=12 ER_TREES=3000 ER_LR=0.04 XF_TAG=_d12 $PY -u exp_xfit.py eval   # -> stage2_xo_d12.json

# 8. test: stage-2 frames, both cross-encoders on the candidate pairs, averaged score, final probabilities
$PY -u predict_ce.py frames
$PY -u predict_ce.py pairs
env $XL CE_NAME=xl  $PY -u cross_encoder.py score_test "$ER_WORK/test_pairs_all.parquet"
env $XL CE_NAME=xl1 $PY -u cross_encoder.py score_test "$ER_WORK/test_pairs_all.parquet"
$PY -u exp_xfit.py test                        # -> xo_test.parquet (mean of both)
CE_SET=xo $PY -u predict_ce.py predict         # stage-1 cut p1 >= 0.02, rivals recomputed
CE_SET=xo PCE_TAG=_d12 PCE_MODEL="$ER_WORK/stage2_xo_d12.json" $PY -u predict_ce.py predict

# 9. submission files: India/US expected-F0.5 selection on the depth-12 model,
#    France fixed 0.85 threshold on the depth-10 model; then validation
#    (the organizers' utils/validate_submission.py, if present at the repository root)
$PY -u final_select.py "$ER_WORK/test_scored_xo_d12.parquet" "$ER_WORK/test_scored_xo.parquet"
if [ -f ../../../utils/validate_submission.py ]; then
  $PY -u ../../../utils/validate_submission.py --check-ids
fi
