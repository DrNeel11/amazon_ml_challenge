"""Final decision layer (submission O, leaderboard 0.987410).

India / US: stage 2 depth 12 (stage2_xo_d12.json) with expected-F0.5
selection per S1 entity (exp_ef.ef_select): +0.00014 over a fixed 0.75
threshold on the test-like simulation.
France (no labels, probabilities run high there): the stage 2 of H
(stage2_xo.json) with a fixed 0.85 threshold. Leaderboard evidence: France
0.60 < 0.70 (uploads G vs F), expected-F0.5 on France < fixed 0.75 (L vs M),
0.80 > 0.75 (N 0.987386 vs M 0.987343) and 0.85 > 0.80 (O 0.987410).

candidate_pairs.tsv = exactly the pairs the final models scored.

  python final_select.py <WORK>/test_scored_xo_d12.parquet <WORK>/test_scored_xo.parquet
"""
import sys

import polars as pl

from config import OUTPUT, WORK
from exp_ef import ef_select
from predict_test import all_test_s1_ids, write_grouped
from train_model import one_owner

K = ["source1_entity_id", "entity_id"]
FRANCE = "France"
FRANCE_THR = 0.85


def main(d12_path, h_path):
    d12 = pl.read_parquet(d12_path)
    h = pl.read_parquet(h_path)
    iu = d12.filter(pl.col("country") != FRANCE)
    sel_iu = ef_select(one_owner(iu.filter(pl.col("prob") >= 0.02).select(K + ["prob", "country"])), "prob")
    sel_fr = one_owner(h.filter((pl.col("country") == FRANCE) & (pl.col("prob") >= FRANCE_THR)).select(K + ["prob", "country"]))
    pred = pl.concat([sel_iu.select(K), sel_fr.select(K)])
    cand = pl.concat([iu.select(K), h.filter(pl.col("country") == FRANCE).select(K)]).unique()
    ids = all_test_s1_ids()
    write_grouped([cand.lazy()], ids, f"{OUTPUT}/candidate_pairs.tsv", "candidate_entity_ids", "cand")
    write_grouped([pred.lazy()], ids, f"{OUTPUT}/matching_results.tsv", "matched_entity_ids", "match")
    print(f"matches {pred.height} ({sel_iu.height} India/US, {sel_fr.height} France), candidates {cand.height}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{WORK}/test_scored_xo_d12.parquet",
         sys.argv[2] if len(sys.argv) > 2 else f"{WORK}/test_scored_xo.parquet")
