# Business Entity Resolution — Pipeline

Blocking + gradient-boosted classifier approach to matching Source-1 business
records against Source-2/3 records across US, India and France.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.12. No GPU required. The pipeline reads `dataset/train/*.tsv` and
`dataset/test/*.tsv` (paths are relative to `code/business_entity_resolution/src/`,
three levels up from the repo root: `../../../dataset/...`).

**Working directory for large intermediates:** every stage below reads/writes
large intermediate parquet files under a working directory referred to as
`$WORK` in this README (this run used `D:/ml_amazon_work`, a separate drive
with enough free space and RAM headroom — the source `.tsv` files and
row-by-row string-similarity scoring over hundreds of millions of candidate
pairs do not fit comfortably in memory or on a constrained system drive). Edit
the `PP` / `CAND` / `FEAT_DIR` / `PRUNED_DIR` / output-path constants at the
top of each script in `src/` to point at wherever you have space; nothing
else needs to change. Final outputs always go to the repo's own `output/`
folder.

## Pipeline (run in order)

1. **`preprocess.py`** — normalizes each raw source file into
   `$WORK/pp/{split}_{s1,s2,s3}/*.parquet`: lowercased/transliterated/
   punctuation-stripped name and address strings, plus `name_tokens`,
   `addr_tokens` (significant words) and `digit_tokens` (house/PIN/ZIP
   numbers) list columns used for blocking. Transliteration
   (`text-unidecode`) turns non-Latin script into an approximate Latin
   phonetic form so cross-script comparison is possible. Run:
   ```python
   from preprocess import preprocess_to_parquet
   preprocess_to_parquet("../../../dataset/train/train_source1.tsv", "$WORK/pp/train_s1")
   # ... one call per (split, source) — see the __main__ block pattern in build_candidates.py
   ```

2. **`build_candidates.py`** — blocking / candidate generation. For every
   `(split, country, source1-vs-other)` combination, unions three inverted-
   index token joins (name tokens, address tokens, address digit tokens),
   each with its own corpus-wide document-frequency cap so combinatorially-
   common words don't blow up the candidate space (see the module docstring
   in `blocking.py` for why a single global cutoff doesn't work on this
   dataset). Writes `$WORK/candidates/{split}_{country}/{s2,s3}.parquet`.
   ```bash
   python build_candidates.py train test
   ```

3. **`build_features.py`** — joins each candidate pair back to its two source
   records and computes similarity features (`features.py`): character-level
   and token-level ratios on name and address, token-set Jaccard, digit/
   postal-code overlap, length and first-token signals. Streams in bounded
   chunks (candidate volume is ~275M rows total — far more than fits in RAM
   at once). Train rows also get an `is_match` label from
   `train_ground_truth.tsv`. Writes
   `$WORK/features/{split}_{country}_{s2,s3}/part-*.parquet`.
   ```bash
   # one combo at a time — see the memory-safety note below
   python build_features.py train India s2
   python build_features.py train India s3
   python build_features.py train US s2
   python build_features.py train US s3
   python build_features.py test India s2
   python build_features.py test India s3
   python build_features.py test US s2
   python build_features.py test US s3
   python build_features.py test France s2
   python build_features.py test France s3
   ```
   **Run combos sequentially, not in parallel.** This was tuned on a machine
   with ~16-32GB RAM; three combos launched concurrently exhausted memory
   and caused a silent partial write in one case (caught by the row-count
   check at the end of `run()` — if a combo's written row count doesn't
   match its candidate count, the script raises rather than leaving bad
   output on disk).

4. **`prune_candidates.py`** — the challenge ranks a *smaller* per-entity
   candidate set higher, independent of the F_0.5 leaderboard score, and raw
   blocking is deliberately wide (recall-first). This stage ranks each
   entity's candidates by a cheap proxy score (`max()` of the raw name/addr
   similarity ratios already computed in `build_features.py`'s output — no
   model involved, so `candidate_pairs.tsv` keeps a meaning distinct from
   `matching_results.tsv`) and keeps only the top K=15. K was picked by
   direct measurement against exact train labels (`analyze_pruning.py`):
   K=15 retains 98.5% of blocking's own recall at 13.3% of the raw volume.
   Runs on both train (for training the classifier on the same distribution
   it'll see at inference) and test. Writes
   `$WORK/pruned_features/{split}_{country}_{s2,s3}/part-*.parquet`.
   ```bash
   python prune_candidates.py
   ```

5. **`train_model.py`** — splits Source-1 entities (not rows) 80/20 by a
   hash of `entity_id` so validation entities are never touched during
   training. Trains an `xgboost.XGBClassifier` (hist tree method,
   `scale_pos_weight` set from the training class balance) on the *pruned*
   train set — small enough (~35M rows) after pruning to train on directly
   and in full, no negative downsampling needed. Validation scoring runs the
   same pruned candidate set for held-out entities and sweeps a probability
   threshold to maximize macro-averaged per-entity F_0.5 — matching exactly
   how the challenge scores submissions, including entities blocking/pruning
   left zero candidates for (predicted empty) and true singletons. Saves
   `models/xgb_matcher.json` and `models/threshold.json`.
   ```bash
   python train_model.py fit
   python train_model.py tune
   ```
   **Run `fit` and `tune` as two separate invocations, not a combined
   script.** On the memory-constrained machine this was built on (no
   pagefile — see below), keeping each phase in its own fresh process
   avoided allocator fragmentation building up across both phases in one
   long-running process.

6. **`predict_test.py`** — scores every *pruned* test candidate row with the
   trained model in chunks, keeps rows at/above the tuned threshold, and
   writes both submission files: `output/candidate_pairs.tsv` (every pruned
   candidate, grouped per S1 entity — the exact set fed to the model) and
   `output/matching_results.tsv` (the thresholded predictions, grouped per
   S1 entity). Every `test_source1.tsv` entity gets a row in both files,
   empty when no match/candidate exists.
   ```bash
   python predict_test.py
   ```

7. Validate before submitting:
   ```bash
   python ../../../utils/validate_submission.py \
       --matching ../../../output/matching_results.tsv \
       --candidate ../../../output/candidate_pairs.tsv \
       --test-dir ../../../dataset/test
   ```

## Diagnostic / tuning utilities (not part of the production run path)

- **`eval_blocking.py`** — sweeps name/address/digit document-frequency caps
  against sampled ground-truth recall while tuning `build_candidates.py`'s
  constants. Kept for reproducibility of that tuning process.
- **`analyze_pruning.py`** — measures, from exact train labels, how much
  true-match recall survives pruning to the top-K candidates per entity at
  several K values. Produced the table `prune_candidates.py`'s K=15 default
  is based on.

## A note on the memory environment this was built on

The development machine's system drive was essentially full (a few GB free),
which left Windows unable to allocate a pagefile — no virtual-memory cushion
above physical RAM. Operations that should trivially fit in 32GB (a
`group_by` with list aggregation, a window-function rank, even a single
`to_numpy()` call producing a multi-GB float64 array) failed unpredictably as
a result. Every script that touches a non-trivial row count was built around
this: chunked streaming reads (`collect_batches`), `sink_parquet` instead of
`.collect()`, manual hash-bucketed disk partitioning instead of large
in-memory `group_by`/`rank` calls (see `predict_test.py`'s `write_grouped`
docstring and `prune_candidates.py`), float32 instead of the default float64
`to_numpy()` upcast, and `train_model.py`'s split into separately-invoked
`fit`/`tune` stages. None of this is necessary on a machine with normal
virtual memory headroom, but it's why the code looks more defensive about
memory than the data volumes alone would suggest.

## Module map

| File | Role |
| --- | --- |
| `normalize.py` | Shared vocab: legal-suffix stopwords, address abbreviation expansions |
| `preprocess.py` | Vectorized (polars) text cleaning + tokenization |
| `blocking.py` | Inverted-index candidate generation with per-field frequency caps |
| `build_candidates.py` | Driver: runs blocking for every split/country/source combo |
| `features.py` | Pairwise similarity feature computation (rapidfuzz + token-set Jaccard) |
| `build_features.py` | Driver: joins candidates to records, computes features, labels train rows |
| `prune_candidates.py` | Prunes each entity's candidates to the top-K by proxy score |
| `train_model.py` | Trains the classifier (`fit`) and tunes the decision threshold (`tune`) |
| `predict_test.py` | Scores pruned test candidates, writes the two submission TSVs |
| `eval_blocking.py` | Blocking-parameter tuning/diagnostic tool (not part of the run path) |
| `analyze_pruning.py` | Pruning K-selection diagnostic tool (not part of the run path) |
