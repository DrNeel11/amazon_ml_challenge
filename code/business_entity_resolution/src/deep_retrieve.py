"""Deep second-pass retrieval for pairs the main TF-IDF retrieval missed.

Top-120 on the "all" view and top-60 on the "name" view, keeping only pairs
that are not already in the main candidate files. The new pairs are scored by
the two XLM-R cross-encoders only; a pair is accepted when both are very
confident and the record is unclaimed (threshold set on validation).

  python deep_retrieve.py train   # validation S1 entities only -> <WORK>/deep_train.parquet
  python deep_retrieve.py test    # all test S1 -> <WORK>/deep_test.parquet
"""
import os
import sys
import time

import numpy as np
import polars as pl

from config import CANDS, PP
from tfidf_blocking import VIEWS, build_matrix, build_vocab
from tfidf_candidates import MAX_DF, parallel_topk, s1_rows, split_countries

DEEP = {"all": 120, "name": 60}
T0 = time.time()


def run(split):
    out = []
    for c in split_countries(split):
        corpus = [pl.scan_parquet(f"{PP}/{split}_{s}/*.parquet").filter(pl.col("country") == c) for s in ("s1", "s2", "s3")]
        s1 = s1_rows(split, c)
        if split == "train":  # validation entities only (train_model.sampled_ids: hash(seed=42) % 10000 < 2000)
            s1 = s1.filter(pl.col("entity_id").hash(seed=42) % 10000 < 2000)
        have = pl.concat([pl.read_parquet(f"{CANDS}/{split}_{c}_{s}.parquet", columns=["source1_entity_id", "entity_id"])
                          for s in ("s2", "s3")])
        for v, k in DEEP.items():
            vocab = build_vocab(VIEWS[v], corpus, MAX_DF)
            ids1, A = build_matrix(VIEWS[v], s1, *vocab)
            for i, src in enumerate(("s2", "s3")):
                ids2, B = build_matrix(VIEWS[v], corpus[i + 1], *vocab)
                r, cc = parallel_topk(A, B.T.tocsr(), k, f"deep_{split}_{c}_{src}_{v}")
                d = pl.DataFrame({"source1_entity_id": ids1.gather(r), "entity_id": ids2.gather(cc)})
                d = d.join(have, on=["source1_entity_id", "entity_id"], how="anti").with_columns(pl.lit(c).alias("country"))
                out.append(d)
                print(f"[{time.time() - T0:.0f}s] {split}/{c}/{src}/{v}: new pairs {d.height}", flush=True)
    res = pl.concat(out).unique(subset=["source1_entity_id", "entity_id"])
    res.write_parquet(f"{os.environ.get('ER_WORK')}/deep_{split}.parquet")
    print(f"[{time.time() - T0:.0f}s] wrote deep_{split}: {res.height} pairs", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
