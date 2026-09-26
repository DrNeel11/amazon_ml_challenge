"""Compute features for every TF-IDF candidate file; label train rows.

Input:  D:/ml_amazon_work/tfidf_cands/{split}_{country}_{src}.parquet
Output: D:/ml_amazon_work/feats/{split}_{country}_{src}/part-*.parquet

The per-entity list context (ranks, gap-to-best) needs each S1 entity's full
candidate list, so it is computed on the whole file first; the text joins
and string similarities then run in row chunks to bound memory.
"""
import os
import sys
import time

import numpy as np
import polars as pl

from features import add_features, common_addr_words, list_context, text_table

PP = "D:/ml_amazon_work/pp"
CANDS = "D:/ml_amazon_work/tfidf_cands"
OUT = "D:/ml_amazon_work/feats"
GT = "../../../dataset/train/train_ground_truth.tsv"
CHUNK = 2_000_000


def truth_pairs():
    return (
        pl.scan_csv(GT, separator="\t", infer_schema_length=0)
        .select("source1_entity_id", pl.col("matched_entity_ids").str.split(",").alias("entity_id"))
        .explode("entity_id")
        .drop_nulls()
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("is_match"))
        .collect()
    )


def run(split, country, src, truth=None):
    out_dir = f"{OUT}/{split}_{country}_{src}"
    done = f"{out_dir}/_DONE"
    if os.path.exists(done):  # resumable: a finished part is never rebuilt
        print(f"[{split}/{country}/{src}] already built, skipping", flush=True)
        return
    path = f"{CANDS}/{split}_{country}_{src}.parquet"
    cand = pl.read_parquet(path)
    cand = cand.with_columns([pl.Series(k, v) for k, v in list_context(cand).items()])

    def scan(s):
        return pl.scan_parquet(f"{PP}/{split}_{s}/*.parquet").filter(pl.col("country") == country)

    common = common_addr_words(scan("s1"))

    def texts(s):
        return text_table(scan(s), common).collect()

    s1_text = texts("s1").join(cand.select(pl.col("source1_entity_id").alias("entity_id")).unique(), on="entity_id", how="semi")
    other_text = texts(src)

    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))

    t = time.time()
    n_pos = 0
    for i, start in enumerate(range(0, cand.height, CHUNK)):
        f = add_features(cand.slice(start, CHUNK), s1_text, other_text, is_s3=(src == "s3"))
        if truth is not None:
            f = f.join(truth, on=["source1_entity_id", "entity_id"], how="left", maintain_order="left").with_columns(
                pl.col("is_match").fill_null(0)
            )
            n_pos += int(f["is_match"].sum())
        f.write_parquet(f"{out_dir}/part-{i:04d}.parquet")
    msg = f"[{split}/{country}/{src}] rows={cand.height} ({time.time() - t:.0f}s)"
    if truth is not None:
        msg += f" positives={n_pos}"
    print(msg, flush=True)
    open(done, "w").close()


COMBOS = {
    "train": [(c, s) for c in ("India", "US") for s in ("s2", "s3")],
    "test": [(c, s) for c in ("India", "US", "France") for s in ("s2", "s3")],
}

if __name__ == "__main__":
    splits = sys.argv[1:] if len(sys.argv) > 1 else ["train", "test"]
    for split in splits:
        truth = truth_pairs() if split == "train" else None
        for country, src in COMBOS[split]:
            run(split, country, src, truth)
