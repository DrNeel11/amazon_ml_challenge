# Business Entity Resolution — Pipeline

Matches every Source-1 business to its noisy copies in Source 2 and Source 3
(US, India, and the unseen test country France). Final leaderboard score:
**0.987410** (macro per-entity F0.5).

```
raw TSV ──► preprocess (+ France patch) ──► TF-IDF retrieval (4 views, forward + reverse)
        ──► pair features ──► stage 1 XGBoost (2 folds)
        ──► transformer cross-encoder: two XLM-RoBERTa-base models fine-tuned on
            "name | address" pairs (cross-fitted), one match score per candidate pair
        ──► stage 2 XGBoost (siblings, rivals, legal form, word alignment,
            record style + the transformer score and its rank among rivals)
        ──► one-owner rule + decision: expected-F0.5 top-m per S1 (India/US),
            threshold 0.85 (France) ──► matching_results.tsv / candidate_pairs.tsv
```

The transformer reads both records' raw text together ("cross-encoder", as
in Ditto) and outputs how likely they are the same business. It is the
largest single gain of the final version: MiniLM took the leaderboard from
0.983085 to 0.984545, XLM-R to 0.986834, the cross-fitted XLM-R pair to
0.987296, and the final decision layer (below) to 0.987410.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.12. An NVIDIA GPU (24 GB) is used for XGBoost (`device="cuda"`) and for
fine-tuning the cross-encoder; set `ER_DEVICE=cpu` to run XGBoost on CPU
(the cross-encoder still needs a GPU in practice). The final run used a GCP
g2-standard-32 (1x L4, 128 GB RAM) plus an n2-highmem-32 for feature building.

**Paths** are in `src/config.py`. Dataset, `models/` and `output/` resolve
relative to the repository root, i.e. two levels above this folder. Put the
provided data there as `dataset/train/…` and `dataset/test/…` (next to
`output/` and `code/`); `train/train_ground_truth.tsv` is read from
`dataset/train/`. Intermediate data (tens of GB) goes to
`$ER_WORK` (default `D:/ml_amazon_work`; e.g. `export ER_WORK=$HOME/work`).

**Models used** (all pretrained weights are open-licensed, far below the
8B-parameter cap, fine-tuned only on the provided training data; no external
data or lookup of any kind):

| Model | License | Parameters | Role |
| --- | --- | --- | --- |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | 118M | earlier cross-encoder (development only) |
| `FacebookAI/xlm-roberta-base` | MIT | 279M | **final cross-encoder** (two fine-tuned copies, cross-fitted) |
| XGBoost classifiers | — | — | trained from scratch |

## Run

`run_all.sh` runs every step in order (about 10 h on the machine above):

```bash
ER_WORK=$HOME/work bash run_all.sh
```

| Step | Command | Output (under `$ER_WORK` unless noted) |
| --- | --- | --- |
| 1 | `preprocess.py`, `build_translit_dict.py`, `preprocess.py` | `pp/{split}_{s1,s2,s3}/` cleaned text, tokens |
| 1b | `fr_patch.py` | France test rows: region/département and dotted legal forms normalized |
| 2 | `tfidf_candidates.py train test` | `tfidf_cands/` candidate pairs + 4 view cosines |
| 3 | `copy_model.py` | `copy_scores.parquet` (record looks like a corrupted copy) |
| 4 | `build_features.py` (per split/country/source) | `feats/` pair features, train labels |
| 5 | `train_model.py fit1 / fit2 / tune` | `models/stage1_fold{0,1}.json`, `models/stage2.json`, validation caches |
| 6 | `cross_encoder.py train / score_pool` (CE_NAME=xl on fold 0, xl1 on fold 1) | `xl_model/`, `xl1_model/`, out-of-fold pool scores |
| 7 | `exp_xfit.py eval` (depth 10, and depth 12 with `ER_DEPTH=12 ER_TREES=3000 ER_LR=0.04 XF_TAG=_d12`) | `stage2_xo.json`, `stage2_xo_d12.json` |
| 8 | `predict_ce.py frames / pairs`, `cross_encoder.py score_test` (both models), `exp_xfit.py test`, `CE_SET=xo predict_ce.py predict` (depth 10, and depth 12 with `PCE_TAG=_d12 PCE_MODEL=…/stage2_xo_d12.json`) | `test_scored_xo.parquet`, `test_scored_xo_d12.parquet` (stage-1 cut p1 >= 0.02) |
| 9 | `final_select.py` | `output/matching_results.tsv`, `output/candidate_pairs.tsv` |

Validate before submitting (`run_all.sh` does this automatically when the
organizers' `utils/validate_submission.py` sits at the repository root):

```bash
python ../../utils/validate_submission.py --check-ids
```

`final_select.py` rebuilds both submission files from the saved test scores in
seconds (it reproduces the submitted files byte for byte), so the decision rule
can be changed without re-running any model.

## Module map

| File | Role |
| --- | --- |
| `config.py` | Shared paths (`ER_WORK`) |
| `normalize.py` | Legal-suffix and address-abbreviation vocabularies |
| `preprocess.py` | Vectorized text cleaning, transliteration, French street abbreviations/articles |
| `build_translit_dict.py` | Native-script → English word dictionary mined from train pairs |
| `segment.py` | Splits glued web-style names ("carpentersunionlocal.com") into S1 words |
| `fr_patch.py` | France-only normalization (region/département, dotted legal forms) |
| `tfidf_blocking.py`, `tfidf_candidates.py` | TF-IDF nearest-neighbour retrieval over name / address / all / cross views |
| `features.py`, `build_features.py` | Pair features: cosines, rapidfuzz similarities, numbers, core name, legal form, list ranks |
| `style.py` | Record style counts (casing, spacing, tags) — fingerprints of the corruption step |
| `copy_model.py` | Character n-gram model: does a record look like a corrupted copy? |
| `token_align.py` | Word-alignment features: typo vs. replaced word (decoys) |
| `stage2.py` | Sibling / rival / legal-form features for the second stage |
| `train_model.py` | Stage-1 and stage-2 training, validation, one-owner rule, metric |
| `cross_encoder.py` | Fine-tunes and runs the transformer cross-encoder |
| `exp_ce.py` | Test-like A/B of stage 2 with different cross-encoders (shared feature helpers) |
| `exp_xfit.py` | Cross-fitted XLM-R score, final stage 2 on all train entities, test score averaging |
| `predict_ce.py` | Test scoring with the final stage 2 |
| `predict_test.py` | Test scoring with the base stage 2 (earlier submissions) |
| `final_select.py` | Final decision layer: expected-F0.5 selection (India/US), 0.85 threshold (France) |
| `exp_ef.py` | Expected-F0.5 top-m selection per S1 entity |
| `rethreshold.py` | Writes submission files from saved scores with thresholds (earlier uploads) |

Diagnostics and experiments kept for reproducibility (not in the run path):
`exp_track1.py` (stage-2 context features, all flat), `exp_pseudo.py`
(pseudo-labelling and threshold transfer between countries), `llm_judge.py`
(zero-shot LLM judge on uncertain pairs, rejected), `exp_pmin.py` (stage-1 cut),
`exp_srcthr.py` (per-source thresholds), `exp_blend.py` (stage-2 blend and oracle
ceilings), `exp_card.py` (score-gap cardinality rule), `exp_rescue.py`
(borderline rescue model), `exp_srcexp.py` (S2/S3 expert models), `exp_ef2.py`
(retrieval oracle, exact expected F0.5), `rescue_keys.py` (exact-key rescue),
`anchor_bridge.py` (cross-source anchor rescue), `deep_retrieve.py` (deeper
retrieval), `exp_frtext.py` (France text normalization for the cross-encoder),
and the first-version
blocking tools `blocking.py`, `build_candidates.py`, `eval_blocking.py`,
`prune_candidates.py`, `analyze_pruning.py`.
