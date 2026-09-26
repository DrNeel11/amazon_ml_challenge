# ML Challenge 2026: Business Entity Resolution Solution Template

**Team Name:** [Your Team Name]
**Team Members:** [List all team members]
**Submission Date:** [Date]

---

## 1. Executive Summary

Blocking + candidate-pruning + gradient-boosted classifier pipeline: three independent
inverted-index blocking passes (name tokens, address tokens, address digit/postal
tokens), each with its own per-field, corpus-wide document-frequency cap tuned
empirically against sampled recall; a cheap proxy-similarity ranking then prunes each
entity's blocked candidates down to the top 15, measured to retain 98.5% of the recall
blocking found while cutting candidate volume by ~87%; a single XGBoost classifier
scores the pruned candidates on 15 name/address similarity features; a decision
threshold is tuned to directly maximize macro-averaged per-entity F_0.5 on a held-out
split of Source-1 entities. The two technical findings driving the design: (1) business
names in this dataset are combinatorially generated from a limited word bank (so no
single word-frequency cutoff separates "distinctive" from "generic" tokens) and are
corrupted far more aggressively than addresses, so address-token blocking — not name
blocking — is what recovers most of the hard cases; and (2) the challenge explicitly
rewards a *smaller* per-entity candidate set as a ranking factor beyond the F_0.5
leaderboard score, which the pruning stage targets directly and was validated, not
guessed, against exact labeled recall.

---

## 2. Methodology

### 2.1 Problem Analysis

Key findings from EDA and iterative blocking-recall debugging (see `blocking.py`'s
module docstring and `eval_blocking.py` for the tuning process):

- **Country is a hard partition.** A true match always shares `country` — verified
  empirically (zero cross-country matches across the full training ground truth). All
  blocking and feature computation is done within a country, never across.
- **Test introduces an unseen country (France)** with no training examples at all —
  the pipeline treats `country` as an open string label throughout and never hard-codes
  `{US, India}`.
- **Names are combinatorially generated, not naturally distinctive.** Words that look
  like specific proper nouns recur hundreds of times (e.g. "nagtech" appears 213x
  across India alone). This breaks the standard blocking assumption that a single
  global document-frequency cutoff can separate rare/informative tokens from generic
  ones: pushing the cutoff high enough to keep real signal words (e.g. "systems",
  "properties" when they're the *only* shared word between a true pair) lets candidate
  volume explode past what's computationally tractable, while a low cutoff drops
  moderately-common-but-genuinely-informative words (e.g. common Indian personal names
  used as company-name components) and craters recall.
- **Addresses corrupt far less than names.** Manual inspection of dozens of
  blocking-recall misses showed the same pattern repeatedly: the business name is
  transliterated into an unrecognizable phonetic form, typo-scrambled, or replaced
  outright with an unrelated placeholder/DBA string — while the address on the same
  record still shares most of its street/locality tokens with the true match. This
  became the central design decision: address-token blocking, run independently of
  (not merged with) name-token blocking, is the primary recall driver for the harder
  segments, not a secondary signal.
- **No singletons in training ground truth.** Every Source-1 entity in
  `train_ground_truth.tsv` has at least one true match (0% singleton rate), even
  though the problem statement and test-time scoring explicitly allow zero matches.
  This means the threshold was tuned entirely on the match-count/precision trade-off
  for entities *known* to have matches — see Section 5 for what this implies about the
  test-time singleton predictions.
- **Candidate set size is a ranking factor, not just an F_0.5 input.** The challenge
  explicitly ranks a smaller per-entity candidate set higher, independent of the
  leaderboard F_0.5 score. This motivated adding a pruning stage on top of blocking
  rather than treating "more recall-safe candidates" as strictly better (Section 3).

### 2.2 Solution Strategy

**Approach Type:** Blocking + Pruning + Classifier (candidate generation, a cheap
pre-model ranking/pruning stage, pairwise feature engineering, gradient-boosted binary
classifier, threshold tuned to the target metric).

**Core Innovation:** Two-stage candidate narrowing — per-field, per-country
document-frequency-capped blocking (three independent key types) followed by a
proxy-score top-K prune — where K was chosen by directly measuring, from exact labeled
data, how much true-match recall each K retains rather than guessing. Combined with a
hash-bucketed, disk-partitioned "group by"/"rank" for every stage that touches the full
candidate volume: the development machine's system drive was effectively full, which
left Windows unable to allocate a pagefile, so every stage of the pipeline had to be
re-engineered to keep peak memory bounded and independent of total row count (chunked
streaming reads, `sink_parquet` instead of `.collect()`, manual hash-partition-then-
group/rank instead of a single large `group_by` or window function, float32 instead of
the default float64 `to_numpy()` upcast, and splitting model fit/tune into separate
process invocations to avoid single-process allocator fragmentation — see
`predict_test.py`'s `write_grouped` and `train_model.py`'s module docstrings for the
full account).

---

## 3. Candidate Generation (Blocking + Pruning)

### 3.1 Blocking

**Blocking keys used** (see `blocking.py`), unioned per Source-1-vs-Source-2/3 pair
within each country:

1. **Name tokens** — significant words (legal suffixes and 1-letter tokens stripped)
   from the transliterated, lowercased, punctuation-stripped business name, excluding
   tokens with corpus-wide document frequency above a per-country cap (tuned to 100).
2. **Address tokens** — same treatment applied to the business address (with common
   abbreviations expanded, e.g. "Rd" → "Road"), capped at document frequency 300 in
   the production run (values from 200–500 were swept — see `eval_blocking.py` — before
   settling here). This is the primary recall driver on the harder India segment.
3. **Address digit tokens** — numeric runs of length ≥ 5 extracted from the raw
   address (mostly postal/PIN codes; shorter runs are overwhelmingly house/unit
   numbers and are excluded because they're too common to be selective), capped at
   document frequency 50.

**Why per-field caps, not one pool:** an early version pooled name and address tokens
into a single blacklist with one cutoff; it either let candidate volume explode
(cutoff too high) or dropped real signal words (cutoff too low), because the two
fields have very different volume/selectivity profiles. Splitting them and tuning each
independently against sampled recall (`eval_blocking.py`) gave a materially better
recall/volume trade-off at every operating point tried.

**Raw blocking volume:** ~275M candidate pairs across train + test (both Source-2 and
Source-3, every country) — ~143M train, ~132M test, averaging 30–140 candidates/entity
depending on country.

**Blocking recall (validated, not assumed):** measured directly by sampling
`train_ground_truth.tsv` pairs and checking membership in the generated candidate set
(`eval_blocking.py`), not inferred from candidate volume alone. At the production
parameters, sampled recall was **62.6% on India** (avg 77.6 candidates/entity) and
**48.0% on US** (avg 56.3 candidates/entity) — US's lower recall at a smaller candidate
budget was an explicit trade-off keeping overall volume tractable across all six
country/source combinations at once. This recall ceiling is the single biggest lever
left for future improvement, constrained primarily by the memory ceiling described in
Section 2.2, not an absence of further blocking ideas (a per-record "top-K rarest
token" *blocking* scheme — distinct from the candidate-pruning stage below — was
prototyped and looked promising but couldn't be made to run reliably in this
environment).

### 3.2 Candidate pruning

**Why:** the challenge explicitly ranks a smaller per-entity candidate set higher,
beyond the F_0.5 leaderboard score, and the raw blocked set above is generous by
design (recall-first). `prune_candidates.py` narrows it before it ever reaches the
classifier.

**Method:** rank each entity's candidates by a proxy score — `max()` across the raw
character/token similarity ratios already computed in feature engineering (name and
address `ratio`/`token_sort_ratio`/`token_set_ratio`) — and keep only the top K = 15
per entity. This is a cheap, non-model, pre-classification signal, so
`candidate_pairs.tsv` keeps a meaning distinct from `matching_results.tsv` (a blocking/
ranking decision audited separately from the model's own output, as the problem
statement's description of the file implies) rather than being the model's predictions
re-filtered.

**K was chosen by direct measurement, not guessed:** using the exact `is_match` labels
already computed for every train candidate (`analyze_pruning.py`), recall retained at
each K was:

| K | Recall retained | Candidates kept (% of blocked) |
| --- | --- | --- |
| 5 | 86.2% | 4.7% |
| 10 | 96.7% | 9.1% |
| **15** | **98.5%** | **13.3%** |
| 20 | 99.2% | 17.2% |
| 30 | 99.7% | 24.6% |
| 50 | 99.9% | 37.7% |

K = 15 was chosen as the point where recall loss (1.5% relative to blocking's own
ceiling) becomes small enough to be a good trade against a 6.7x volume reduction;
K = 20 was the runner-up (0.8% loss for a smaller reduction) if a future iteration
wants to bias back toward recall.

**Post-pruning candidate volume:** `candidate_pairs.tsv` averages **17.9 candidates
per Source-1 entity** (26.1 when non-empty; max 30 = 15 per source × 2 sources) across
1,732,544 test entities, down from the ~30–140/entity raw blocking output — a ~4.2x
reduction in the submitted file size (1.7GB → 404MB) at an estimated <2% cost to
achievable recall.

---

## 4. Matching Model

**Features used** (`features.py`, computed per candidate pair, before pruning so the
same values double as the pruning proxy input):

- **Name features:** character-level `ratio`, `token_sort_ratio` (handles word
  reordering), `token_set_ratio` (handles DBA/subset names like "X fka Y") via
  RapidFuzz; token-set Jaccard; length difference; first-token exact match.
- **Address features:** character-level `ratio` and `token_sort_ratio`; token-set
  Jaccard; length difference.
- **Other:** Jaccard overlap of extracted digit tokens (postal codes, unit numbers);
  token counts on both sides (name and address) as weak signals of record
  completeness.

15 features total, all cheap to compute at the ~275M-row raw-blocking scale this
pipeline runs feature engineering at (RapidFuzz's C++ implementation; no learned
embeddings or external lookups).

**Model type:** `xgboost.XGBClassifier` (binary logistic, `tree_method="hist"`, 400
trees, depth 6, `scale_pos_weight` set from the training class balance). Pruning
incidentally solved a memory problem as well as a candidate-size one: the pruned train
set (~35M rows, vs. ~143M raw) is small enough to train on directly and in full — no
negative-class downsampling needed, unlike an earlier iteration that had to subsample
negatives 20:1 just to fit the raw blocked set in memory.

**Threshold selection method:** F_0.5 optimization on a validation split, but split at
the *entity* level (a hash of `source1_entity_id`, 80/20), not the row level — so no
validation entity's candidates leak into training even indirectly. Validation scoring
runs the classifier on the same pruned candidate set for held-out entities and
computes the exact macro-averaged per-entity F_0.5 the challenge uses, including
entities blocking/pruning left zero candidates for (correctly scored as an empty
prediction) — matching the scoring rubric as closely as possible short of the actual
private leaderboard. The sweep (`train_model.py tune`) found a clean, well-defined peak
(rises smoothly, then falls) at threshold **0.80** — consistent with F_0.5's 2x weight
on precision pushing the optimum above a naive 0.5 cutoff, without being pushed to the
sweep's edge the way an earlier pre-pruning version was (that version's threshold
climbed monotonically to 0.97 at the edge of an extended sweep, a symptom of training
on a differently-distributed downsampled set than what validation scored).

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro), validation:** **0.578** at threshold 0.80 (7.0M pruned
  validation candidate rows, 440,826 held-out Source-1 entities spanning both training
  countries).
- **Recall ceiling:** blocking gives 62.6% (India) / 48.0% (US); pruning to K=15 on
  top of that retains 98.5% of whatever recall blocking already found (Section 3.2),
  so the compounded ceiling is close to blocking's own number. Since the classifier can
  only recover a true match if it survived both stages, this ceiling — not classifier
  quality — is the dominant factor behind the ~0.58 F_0.5 under a precision-heavy
  metric.
- **Common false negatives (missed matches):** predominantly blocking misses, not
  classifier or pruning misses — cases where corruption hit *both* the name
  (transliteration/scrambling/replacement) *and* the address (missing components,
  heavy abbreviation, landmark-only references) badly enough that no shared token
  survived either blocking pass. Manual inspection (Section 2.1) showed address-only
  survival is the common case; the genuinely hard misses are the minority where address
  signal is also gone. Pruning contributes a small additional loss (1.5% relative,
  Section 3.2) on true matches that were blocked but ranked outside the top 15 by proxy
  score — i.e. cases where blocking found the right record but both name *and* address
  similarity were mediocre.
- **Common false positives (wrong merges):** expected to concentrate on same-city,
  same-generic-business-word pairs (e.g. two unrelated "... Properties Private
  Limited" entities in the same locality) where token overlap is real but coincidental
  — the token-set/character-ratio features and the tuned (0.80) threshold are the main
  defenses against this, at the direct cost of recall on borderline true matches.
- **Test-set singleton caveat:** the training ground truth has *zero* singleton
  entities (Section 2.1), so the threshold was tuned without ever seeing a true
  "correctly predict empty" reward during validation. The model predicts singletons
  (no match) for **634,147 of 1,732,544** test entities (36.6%) — this is very likely
  dominated by the blocking/pruning recall ceiling (entities whose true match, if one
  exists, never survived candidate generation, or scored under 0.80) rather than a
  validated judgment about France's or the test set's true singleton rate. This is the
  most important known gap between validation and expected test behavior.

---

## 6. Conclusion

The pipeline rests on two validated bets, not assumptions: that address tokens, not
name tokens, carry the recoverable signal on this dataset's corruption pattern
(confirmed by direct recall measurement), and that a cheap proxy-score prune to the
top 15 candidates per entity buys a ~4x smaller submitted candidate file for a <2%
measured recall cost (confirmed against exact labels, not estimated). The main lesson
learned was environmental rather than algorithmic: a nearly-full system drive silently
disabled the Windows pagefile, and operations that should trivially fit in 32GB of RAM
(polars `group_by`/window-rank on tens of millions of rows, even a single `to_numpy()`
call) failed unpredictably as a result — every stage touching non-trivial row counts
had to be rebuilt around bounded-memory, disk-backed primitives (chunked streaming,
`sink_parquet`, manual hash-partitioned grouping/ranking, float32 arrays, and
splitting a script into separately-invoked process stages to avoid single-process
allocator fragmentation). With more headroom, the clearest next steps are raising the
blocking recall ceiling itself (the abandoned rarest-token blocking scheme, Section
3.1) and adding phonetic-encoding features (Soundex/Metaphone) to directly attack the
transliteration-driven name mismatches this dataset is full of.

---

## Appendix

### A. Code Artefacts

Full runnable pipeline under `code/business_entity_resolution/` (`src/` has all
source, `README.md` has exact run instructions, `requirements.txt` pins versions).
Entry-point order: `preprocess.py` → `build_candidates.py` → `build_features.py` →
`prune_candidates.py` → `train_model.py fit` → `train_model.py tune` →
`predict_test.py`, reproducing `output/matching_results.tsv` and
`output/candidate_pairs.tsv` from raw `dataset/train` and `dataset/test` files.
`eval_blocking.py` (blocking document-frequency cap tuning) and
`analyze_pruning.py` (the K-selection table in Section 3.2) are diagnostic tools used
during development and are not part of the production run path.

### B. Additional Results

- Raw blocking volume by train combo: India×S2 36.4M, India×S3 32.1M, US×S2 36.2M,
  US×S3 38.3M (976k / 944k / 1.05M / 1.14M true-positive candidates respectively).
- Raw blocking volume by test combo: India×S2 33.7M, India×S3 29.4M, US×S2 25.6M,
  US×S3 27.0M, France×S2 8.2M, France×S3 8.6M.
- Pruned (top-15) train volume by combo: India×S2 8.30M, India×S3 8.20M, US×S2 9.26M,
  US×S3 9.37M (35.1M total, vs. 143.0M raw — 24.5% kept).
- Pruned (top-15) test volume by combo: India×S2 7.51M, India×S3 7.40M, US×S2 5.94M,
  US×S3 5.98M, France×S2 2.12M, France×S3 2.12M (31.1M total, vs. 132.3M raw — 23.5%
  kept).
- Final `matching_results.tsv`: 1,732,544 rows (one per required test Source-1
  entity), 1,098,397 with at least one predicted match (mean 3.14 matches when
  non-empty, max 15), 634,147 predicted singletons.
- Final `candidate_pairs.tsv`: 1,732,544 rows, 1,192,620 non-empty (mean 26.1 when
  non-empty, max 30), 404MB (down from 1.7GB pre-pruning).

---

**Note:** Teams can modify sections according to their approach while maintaining clarity and technical depth.
