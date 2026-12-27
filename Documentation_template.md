# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** xverta
**Team Members:** Akhil Ramalingam, Neelesh Padmanabh, Trisha Janath (PSG College of Technology, Coimbatore)
**Submission Date:** 27 September 2026

---

## 1. Executive Summary

A retrieve-then-rank pipeline. TF-IDF nearest-neighbour retrieval over four text
views (name skeleton, address, whole record, name-vs-address), run in both
directions, recovers 99.1% of the true matches. A stage-1 XGBoost classifier
scores each pair in isolation, and its cut (p ≥ 0.02) leaves 5.64 candidates per
Source-1 entity for the final model. A
stage-2 XGBoost classifier then re-scores it using the rest of the S1 entity's
candidate list (siblings), the other S1 entities that claim the same record
(rivals), legal-form agreement, word alignment (typo vs. replaced word) and
record "style". Its strongest single input is a fine-tuned multilingual
transformer **cross-encoder** (two cross-fitted XLM-RoBERTa-base models,
averaged). A one-owner rule (each S2/S3 record belongs to at most one S1 entity)
and a final decision layer produce the matches: expected-F0.5 selection of the
number of matches per S1 entity for India/US, and a fixed 0.85 threshold for
France.

Two findings drove the final design. (1) The validation split flatters the
model. Test has every S1 owner present and more unowned decoys, so we built a
*test-like simulation*: rivals and one-owner computed over all train+val
entities with 19% of owners dropped. It predicted the India/US leaderboard
score to within 0.001, and every decision after that was made on it. (2)
France has no labels. We measured France's own score from two leaderboard
uploads (overall 0.9831, France 0.962), mined France's corruption patterns from
confident pairs, and handled them explicitly.

**Leaderboard:** 0.987410 (macro F0.5). Test-like India/US simulation: 0.98979.

---

## 2. Methodology

### 2.1 Problem Analysis

- **Country is a hard partition.** No true match crosses countries (0 of 7.6M
  train pairs), so everything runs per country. France appears only in test.
- **Many matches per entity.** On average ~2 copies in S2 and ~2 in S3
  (3.46 per S1). A classifier that ranks candidates must not assume one match.
- **Copies vs. decoys.** True copies go through a corruption step: typos,
  dropped or added words, transliteration into native script and back, legal
  form changes, glued web-style names ("carpentersunionlocal.com"), casing and
  spacing noise, and house numbers changed in 15% of copies. The data also
  contains *decoys*: a different business at the same address whose name has
  one word replaced ("Martin Institute" → "Murray Institute"), and many
  identical-name businesses without an address ("twins").
- **Unowned records.** ~27% of train S2/S3 records (and ~41% of test ones)
  belong to no S1 entity. The generator's corruption leaves fingerprints, so a
  record's own text tells whether it is a copy (AUC 0.85).
- **France (unseen).** Mined from confident France pairs: S1 addresses carry
  the region ("Hauts-de-France") while 26% of copies carry the département
  ("Nord") instead. Names get spurious accents ("çlub", "àmicale"), dotted legal
  forms ("S.A.S."), French street abbreviations ("R.", "Av.", "Bd") and
  template suffixes ("Et Fils", "Groupe", "& Associés").
- **Metric.** Macro per-entity F0.5. Precision weighs double, and a correct
  empty prediction scores 1.0, so every entity counts equally.

### 2.2 Solution Strategy

**Approach type:** retrieval → two-stage gradient boosting with a transformer
cross-encoder feature → global constraint (one owner per record) → threshold.

**Core ideas:**
1. Multi-view TF-IDF retrieval in both directions (S1→record and record→S1).
   Reverse retrieval recovers about half of what forward retrieval misses.
2. List- and claim-aware stage 2. A weak candidate that resembles the entity's
   strongest other candidate is probably a second copy. A candidate that
   another S1 entity claims much more strongly is probably theirs.
3. A Ditto-style cross-encoder fine-tuned on "name | address" pairs. It reads
   both records together and adds judgement that hand-made similarities miss:
   +0.0018 F0.5 on the test-like simulation, confirmed on the leaderboard.
4. A test-like simulation for every decision (see Section 5).

---

## 3. Candidate Generation (Blocking)

### 3.1 Text normalization (`preprocess.py`, `segment.py`, `fr_patch.py`)

- Transliteration of native script (`text-unidecode`), plus a native→English
  word dictionary mined from train pairs (`build_translit_dict.py`).
- Lowercasing, punctuation removal, leet-speak repair, ordinal and number-word
  normalization, and abbreviation expansion. There is a separate French table
  ("r" → rue, "st" → saint, "bd" → boulevard), and French articles are dropped
  from names.
- Glued web-style names are re-split into S1 name words by a unigram
  segmenter. These were 27% of retrieval misses before the fix.
- France only: region/département names stripped from addresses, dotted legal
  forms glued ("s a s" → "sas").

### 3.2 Retrieval (`tfidf_blocking.py`, `tfidf_candidates.py`)

Each record becomes four sparse TF-IDF vectors:

| View | Content | Top-K forward / reverse |
| --- | --- | --- |
| name | consonant-skeleton word keys + character trigrams (robust to transliteration) | 10 / 5 |
| addr | address words and numbers | 10 / – |
| all | name + address together | 20 / 5 |
| cross | S1 name vs. record address and vice versa (swapped fields) | 10 / 5 |

(Wide mode, `ER_WIDE=1`, doubles these lists.) Forward: for each S1 entity,
the top-K records per view. Reverse: for each record, the top-K S1 entities.
The union keeps every view's cosine for every pair.

**Recall (measured on labels):** 99.06% of train true pairs are retrieved, and
99.0% reach the final model.

### 3.3 Candidate set submitted

`candidate_pairs.tsv` is exactly the set the final model scores: the retrieved
pairs whose stage-1 probability is at least 0.02, **5.64 candidates per S1
entity** (9.78M pairs). No filter based on the final model's own output is
applied. The final matches are a subset of it.

The 0.02 stage-1 cut was chosen on the test-like simulation: from 0.01 to 0.02
the F0.5 changes by -0.00001 and candidates drop by 10%. 0.03 would save
another 5% but drops twice as many true pairs that the cross-encoder still
recognizes, so it was not used.

---

## 4. Matching Model

### 4.1 Stage 1 (`features.py`, `style.py`, `copy_model.py`, `train_model.py fit1`)

Per pair, about 90 features:

- four view cosines and their rank/gap within the S1 entity's list
- rapidfuzz ratio / token-set / partial ratios on the cleaned name, its
  consonant skeleton, the "core" name (legal forms and generic words removed)
  and the address
- house-number equality, digit Jaccard, street-word overlap
- legal-form agreement or conflict
- record completeness
- record style counts (casing, doubled spaces, tags, native script) for both
  sides
- `rec_copy`: the score of a character n-gram model saying whether the record
  looks like a corrupted copy at all

XGBoost (depth 10, 1500 trees), trained twice on entity-level folds so that
stage 2 gets out-of-fold scores.

### 4.2 Stage 2 (`stage2.py`, `token_align.py`, `train_model.py fit2`)

Adds context features to each pair:

- **Siblings:** the best and second-best stage-1 score among the entity's other
  candidates, and the candidate's similarity to the strongest sibling.
- **Rivals:** how many S1 entities claim the record, this entity's rank among
  them, and the gap to the best rival (`rival_gap`, the most important feature).
- **Legal form:** equal or conflicting, and how many S1 "twins" share the core
  name but differ in legal form.
- **Word alignment:** for each word, its best fuzzy match on the other side. A
  typo leaves every word matched; a decoy leaves one replaced word, often an
  existing S1 vocabulary word.
- **Cross-encoder** (`cross_encoder.py`): see 4.3. Also its rank among the
  record's claimants and within the entity's list.

XGBoost, depth 10, 2000 trees.

### 4.3 Transformer cross-encoder

**Final model:** `FacebookAI/xlm-roberta-base` (MIT, 279M parameters) with a
classification head, fine-tuned on "name | address [SEP] name | address"
pairs. It was first developed with
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0,
118M), which the final pipeline no longer uses.

- 1.6M training pairs: 800k positives, plus the hardest negatives by stage-1
  score.
- One epoch, AdamW (learning rate 2e-5 for XLM-R, 3e-5 for MiniLM), fp16,
  max length 96, on one NVIDIA L4 (XLM-R: 65 min per model).

**Cross-fitting and leakage control:** train entities are split by hash into
two CE folds, and one XLM-R model is fine-tuned on each. Every train row gets
the score of the model that did *not* see its entity, so stage 2 can train on
all train entities with out-of-sample scores. Validation and test rows get the
average of both models; neither saw them.

| Cross-encoder | AUC alone (val pairs) | Stage 2 F0.5 (simulation) |
| --- | --- | --- |
| none | - | 0.98680 |
| MiniLM | 0.9940 | 0.98864 |
| XLM-R (one model, half the train entities) | 0.9967 | 0.98945 |
| MiniLM + XLM-R | - | 0.98945 |
| **XLM-R cross-fitted pair (all train entities)** | - | **0.98965** |

XLM-R fixes 31% of MiniLM's pair errors, while MiniLM fixes 10% of XLM-R's.
The cross-fitted pair is better than the single model at all nine thresholds
tested (0.50-0.90).

### 4.4 Decision

1. One-owner rule: each S2/S3 record is kept only for its highest-probability
   S1 entity.
2. Per-country decision (`final_select.py`):

**India/US: expected-F0.5 selection.** For each S1 entity, the candidates
(after one-owner) are sorted by probability. Keeping the top m gives
E[F0.5](m) ≈ 1.25·Σp_top-m / (0.25·Σp_all + m), and m = 0 is worth
Π(1 − p). The m with the largest expectation is kept (`exp_ef.py`,
`final_select.py`): +0.00006 over a fixed threshold, and +0.00014 together with
the depth-12 stage 2.

**France: threshold 0.85.** France has no labels; its threshold was set with one-variable leaderboard uploads: 0.60 < 0.70 (G vs F), 0.80 > 0.75 (N vs M) and 0.85 > 0.80 (O vs N), with shrinking gains (+0.000043, +0.000024). France's probabilities run high (the stage-2 model never saw French data), so
it needs a stricter cut than India/US's simulation optimum (0.75), and the
expected-F0.5 rule, which takes probabilities at face value, scored lower there
(L vs M, Section 5.2).

---

## 5. Results & Error Analysis

### 5.1 Evaluation protocol

Validation entities are held out by hash of the S1 id. On validation, rival
features and one-owner would only see validation entities, so they would miss
the owners that sit in the train split. 70% of validation false positives came
from exactly those records. The **test-like simulation** therefore:

- computes rivals and one-owner over all train+val entities
- drops 19% of owners so the unowned-record rate matches test
- scores only validation entities

It predicted the India/US leaderboard score (0.987) within 0.001.

### 5.2 Scores

| Version | Change | Simulation (India/US) | Leaderboard |
| --- | --- | --- | --- |
| v4 | two stages + legal form | – | 0.981132 |
| v6 | wide + reverse retrieval, copy model | 0.9868 | 0.983085 |
| E | + MiniLM cross-encoder, France normalization | 0.98864 | 0.984545 |
| F | XLM-R cross-encoder instead of MiniLM (France 0.70) | 0.98945 | 0.986834 |
| G | = F with France threshold 0.60 (probe) | 0.98945 | 0.986653 |
| H | cross-fitted XLM-R pair, stage 2 on all train entities, France 0.75 | 0.98965 | 0.987296 |
| L | + stage 2 depth 12 and expected-F0.5 selection, all countries | 0.98979 | 0.987192 |
| M | L for India/US, H for France (0.75) | 0.98979 | 0.987343 |
| N | = M with France threshold 0.80 | 0.98979 | 0.987386 |
| **O (final)** | = M with France threshold 0.85 | **0.98979** | **0.987410** |

L vs M isolates France: expected-F0.5 selection takes the probabilities at face
value, and France's run high (as upload G also showed), so France keeps a
fixed threshold, and N and O show stricter ones (0.80, 0.85) are better there.

**France measured on the leaderboard.** An upload with France blanked out
(0.848) against the full one gives France ≈ 0.962 versus India/US ≈ 0.987 for
v6. With the India/US part known from the simulation, the later uploads put
France at ≈ 0.962 (E) → ≈ 0.973 (F) → ≈ 0.975 (H).

The multilingual transformer was the lever for France: XLM-R moved France about
+0.011, while India/US moved +0.0008. Label-free diagnostic: the number of
candidates per S1 that the cross-encoder calls a match fell from 5.25 (MiniLM)
to 3.52 (XLM-R) in France, the India/US level (3.3-3.4).

### 5.3 What limits the score

- **Retrieval misses:** 1.0% of true pairs never reach stage 2.
- **Decoys and twins:** in pairs with the same name but a different house
  number or street, 67% are true copies. The generator changes house numbers in
  15% of real copies, so no hard rule separates them. The model accepts such
  pairs at 99.1% precision; the rest are the main remaining error.
- **France:** uncertain pairs per entity are 0.12 (0.14 before XLM-R), against
  0.05-0.06 for India/US. Mostly same-name / different-street and no-address
  cases, with no labels to learn France-specific evidence.
- **Where the rest is, by oracles on the simulation.** Keeping H's number of
  matches per S1 but choosing the true candidates first gives 0.98972
  (+0.00007): selection within a list is essentially solved. Keeping H's
  ranking but choosing the best number of matches per S1 gives 0.99574
  (+0.0061). The remaining India/US error is almost entirely a missing last
  copy (true 3 → predicted 2, 4 → 3, and so on). That copy sits just under the
  threshold among look-alikes, so no global threshold recovers it.

### 5.4 Tried and rejected (measured, not guessed)

| Idea | Result |
| --- | --- |
| Record-side claim features, copy-count priors, 3-seed ensembles (`exp_track1.py`) | ±0.00007 (flat) |
| Separate thresholds for S2 and S3 | 0.98864 → 0.98864 |
| Pseudo-labelling an unlabelled country (train India, pseudo-label US) | 0.98711 → 0.98627 (worse) |
| Stricter threshold for the unseen country | optimum moves opposite ways (India→US 0.92, US→India ≤ 0.60) |
| Zero-shot LLM judge on uncertain pairs (Qwen2.5-7B-Instruct, Apache-2.0) | AUC 0.57 vs. 0.75 for stage 2 on the same hard pairs |
| List-normalized cross-encoder features (softmax, entropy, gap to list best, model disagreement) | 0.98945 → 0.98942 |
| Blending the single-XLM-R and cross-fitted stage 2 | best at 100% cross-fitted (0.98965) |
| France threshold 0.60 (leaderboard probe G) | 0.986834 → 0.986653 |
| Adaptive count: extend lists by score gap (`exp_card.py`) | no change (stage-2 scores are near-binary) |
| Borderline rescue model on H's 0.2–0.75 band (both XLM-R scores, disagreement, record exclusivity; `exp_rescue.py`) | band AUC 0.6576 → 0.6603, F0.5 +0.00001 |
| Deeper stage 2 (depth 12, 3000 trees) + expected-F0.5 selection per S1 (`exp_ef.py`) | 0.98965 → 0.98979 on the simulation, better on both halves (upload L) |
| Retrieval oracle: add every true pair retrieval missed (`exp_ef2.py`) | 0.98979 → 0.99291: ~1% of true pairs never retrieved cost +0.0031 |
| Deterministic exact-key rescue of never-retrieved pairs (`rescue_keys.py`) | 0 pairs (same name + address) / 710 pairs at 0.7% precision (same name + numbers) |
| Cross-source anchor bridge (reciprocal nearest neighbour of a confident match; `anchor_bridge.py`) | strictest rule: 1,988 pairs at 0.35% precision, F0.5 −0.00117 |
| Source-specific stage-2 experts for S2 and S3 (`exp_srcexp.py`) | best blend = shared model alone |

---

## 6. Conclusion

Most of the gain came from three places:

- retrieval recall (four views, both directions, name segmentation)
- context in stage 2 (siblings, rivals, legal form, word alignment)
- a fine-tuned multilingual cross-encoder, which also carried most of the
  France improvement (≈ 0.962 → 0.975)

Building a test-like evaluator was the most important process decision. It
turned validation from optimistic (0.985) into predictive (0.987 vs. 0.987 on
the leaderboard). That let us reject many plausible ideas without spending
uploads.

Main lesson on the unseen country: rules mined from the data (the region vs.
département swap) are safer than generic domain adaptation. Pseudo-labels and
a zero-shot LLM both failed on a labelled proxy.

Next steps: the retrieval oracle puts the largest remaining gain (+0.0031) in the ~1% of true pairs that retrieval never finds. Exact keys and cross-source bridges recover only planted decoys (precision below 1%), so those pairs need a new fuzzy retrieval channel whose pairs go through the full scoring chain (features, stage 1, both cross-encoders, stage 2). Also worth trying: transitive candidate generation (S1 → accepted S2 copy → its
nearest S3 records, and the reverse) to recover retrieval misses, and more
evidence for the missing last copy (the cardinality oracle puts that ceiling at
+0.006 on India/US; a score-gap rule and count priors gave nothing, because
stage-2 scores are near-binary and S2/S3 copy counts are nearly independent,
correlation 0.12).

---

## Appendix

### A. Code Artefacts

`code/business_entity_resolution/`: `src/` (all code), `README.md` (setup, run
order, module map), `requirements.txt`, and `run_all.sh`, which reproduces the
submission end to end.

Model files are not shipped in the zip (the two fine-tuned XLM-R models are
about 1.1 GB each); `run_all.sh` retrains every model from the provided
training data. GPU training (XGBoost hist, transformer fine-tuning) is not
bit-exact, so a full rerun can differ in the last decimals. `final_select.py` reproduces the
submitted files byte for byte from the saved test scores.

### B. Additional Results

- Final `matching_results.tsv`: 1,732,544 rows, 5,821,914 matched pairs (3.36
  per S1; India/US 4,969,967, France 851,947), 100,412 entities with no match.
- Final `candidate_pairs.tsv`: 9.78M pairs (5.64 per S1), 33,637 entities with
  no candidate.
- Final stage-2 top features: depth-10 model `rival_gap` 0.59, `xo`
  (cross-encoder) 0.22; depth-12 model `rival_gap` 0.34, `xo` 0.31,
  `xo_rank_claim` 0.06.
- Compute: GCP n2-highmem-32 (retrieval and features) and g2-standard-32 with
  one NVIDIA L4 (XGBoost on GPU, cross-encoder).
