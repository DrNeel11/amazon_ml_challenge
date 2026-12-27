"""Re-write the submission files from saved test scores (predict_test.py
writes <WORK>/test_scored.parquet) without re-running either stage.

  python rethreshold.py 0.70                  # one threshold for all countries
  python rethreshold.py 0.70 France=0.60      # per-country override
  python rethreshold.py 0.70 France=off       # diagnostic: no France matches
  python rethreshold.py 0.70 --cand-min 0.05  # also trim candidate_pairs.tsv
  python rethreshold.py 0.70 --scores <WORK>/test_scored_ce.parquet  # other score file

candidate_pairs.tsv keeps every pair with prob >= --cand-min (default: all
scored pairs, i.e. everything that passed the stage-1 filter) plus every
predicted match, so the validator's "matches within candidates" rule holds.
"""
import sys

import polars as pl

from config import OUTPUT, WORK
from predict_test import all_test_s1_ids, write_grouped
from train_model import one_owner


def main(argv):
    base = float(argv[0])
    per, cand_min, src = {}, None, f"{WORK}/test_scored.parquet"
    rest = argv[1:]
    while rest:
        a = rest.pop(0)
        if a == "--cand-min":
            cand_min = float(rest.pop(0))
        elif a == "--scores":
            src = rest.pop(0)
        else:
            c, v = a.split("=")
            per[c] = None if v == "off" else float(v)
    scored = pl.read_parquet(src)
    thr = pl.lit(base)
    for c, v in per.items():
        thr = pl.when(pl.col("country") == c).then(pl.lit(2.0 if v is None else v)).otherwise(thr)
    pred = one_owner(scored.filter(pl.col("prob") >= thr).select("source1_entity_id", "entity_id", "prob"))
    s1_ids = all_test_s1_ids()
    cand = scored if cand_min is None else pl.concat([
        scored.filter(pl.col("prob") >= cand_min).select("source1_entity_id", "entity_id"),
        pred.select("source1_entity_id", "entity_id"),
    ]).unique()
    write_grouped([cand.lazy()], s1_ids, f"{OUTPUT}/candidate_pairs.tsv", "candidate_entity_ids", "cand")
    write_grouped([pred.lazy()], s1_ids, f"{OUTPUT}/matching_results.tsv", "matched_entity_ids", "match")
    print(f"threshold={base} overrides={per} cand_min={cand_min}: "
          f"{pred.height} matches ({pred.height / s1_ids.height:.2f}/S1), "
          f"{cand.height} candidates ({cand.height / s1_ids.height:.2f}/S1)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
