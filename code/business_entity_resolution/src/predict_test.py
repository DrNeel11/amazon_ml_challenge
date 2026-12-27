"""Score every test candidate pair, apply the tuned threshold and the
one-owner constraint, and write the two submission files:

  output/candidate_pairs.tsv   -- the candidates the final matcher runs on
                                  (TF-IDF blocking -> stage-1 filter), per S1
  output/matching_results.tsv  -- final matches, per S1 entity

Every test_source1 entity gets a row in both files (empty list if none).
"""
import json
import os

import polars as pl

from train_model import THRESH_PATH, one_owner, score_both_stages

from config import OUTPUT as OUT_DIR, PP, WORK
from tfidf_candidates import split_countries
COUNTRIES = split_countries("test")
N_BUCKETS = 32


def all_test_s1_ids():
    return pl.scan_parquet(f"{PP}/test_s1/*.parquet").select(
        pl.col("entity_id").alias("source1_entity_id")
    ).collect()


def write_grouped(pair_lfs, s1_ids_df, out_path, id_col_name, tmp_prefix):
    """Group (source1_entity_id, entity_id) pairs into one comma-joined row
    per S1 entity and write the required TSV.

    A single polars group_by with list aggregation over the full ~100M+
    candidate pairs panicked the allocator on this machine (no pagefile —
    see README), so rows are first hash-partitioned by source1_entity_id into
    N_BUCKETS files (every row of an entity lands in the same bucket), then
    each small bucket is grouped on its own.
    """
    part_dir = f"{WORK}/{tmp_prefix}_parts"
    os.makedirs(part_dir, exist_ok=True)
    for f in os.listdir(part_dir):
        os.remove(os.path.join(part_dir, f))

    file_idx = 0
    for lf in pair_lfs:
        for batch in lf.select("source1_entity_id", "entity_id").collect_batches(chunk_size=2_000_000):
            if batch.height == 0:
                continue
            batch = batch.with_columns((batch["source1_entity_id"].hash(seed=7) % N_BUCKETS).alias("_b"))
            for key, sub in batch.partition_by("_b", as_dict=True).items():
                b = key[0] if isinstance(key, tuple) else key
                sub.drop("_b").write_parquet(f"{part_dir}/b{b}_{file_idx:06d}.parquet")
            file_idx += 1

    grouped_parts = []
    for b in range(N_BUCKETS):
        files = [f for f in os.listdir(part_dir) if f.startswith(f"b{b}_")]
        if not files:
            continue
        df = pl.concat([pl.read_parquet(f"{part_dir}/{f}") for f in files])
        grouped_parts.append(
            df.group_by("source1_entity_id")
            .agg(pl.col("entity_id").unique().sort().str.join(",").alias(id_col_name))
        )
    grouped = pl.concat(grouped_parts) if grouped_parts else pl.DataFrame(
        {"source1_entity_id": [], id_col_name: []}, schema={"source1_entity_id": pl.String, id_col_name: pl.String}
    )
    full = s1_ids_df.join(grouped, on="source1_entity_id", how="left").with_columns(
        pl.col(id_col_name).fill_null("")
    )
    full.sort("source1_entity_id").write_csv(out_path, separator="\t", quote_style="never")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    s1_ids = all_test_s1_ids()
    print(f"test S1 entities: {s1_ids.height}", flush=True)

    with open(THRESH_PATH) as fh:
        cfg = json.load(fh)
    print(f"threshold={cfg['threshold']} one_owner={cfg['one_owner']}", flush=True)

    # score_both_stages returns exactly the pairs that pass the stage-1
    # candidate filter (p1 >= stage2.P_MIN) — the set the final stage-2
    # matcher runs inference over, i.e. the last filtering stage, which is
    # what candidate_pairs.tsv must contain.
    scored = pl.concat([
        score_both_stages("test", c, None).with_columns(pl.lit(c).alias("country")) for c in COUNTRIES
    ])
    # Keep the scores: a new threshold / per-country rule is then a matter of
    # seconds (rethreshold.py) instead of re-running both stages.
    scored.write_parquet(f"{WORK}/test_scored.parquet")
    write_grouped([scored.lazy()], s1_ids, f"{OUT_DIR}/candidate_pairs.tsv", "candidate_entity_ids", "cand")
    print(f"wrote candidate_pairs.tsv ({scored.height} pairs, {scored.height / s1_ids.height:.1f}/S1)", flush=True)

    pred = scored.filter(pl.col("prob") >= cfg["threshold"]).select("source1_entity_id", "entity_id", "prob")
    if cfg["one_owner"]:
        pred = one_owner(pred)
    print(f"predicted pairs={pred.height}", flush=True)

    write_grouped([pred.lazy()], s1_ids, f"{OUT_DIR}/matching_results.tsv", "matched_entity_ids", "match")
    print("wrote matching_results.tsv", flush=True)


if __name__ == "__main__":
    main()
