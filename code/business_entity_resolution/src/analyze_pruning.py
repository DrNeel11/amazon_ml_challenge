"""Measure how much labeled true-match recall survives pruning the blocked
candidate set down to the top-K candidates per S1 entity, ranked by a cheap
proxy score computed from already-available similarity features (no model
inference — this has to stay a pre-model blocking/pruning decision so
candidate_pairs.tsv keeps meaning distinct from matching_results.tsv).

Uses the *exact* is_match labels already computed for every train candidate,
so this is a direct measurement, not a sampled estimate. Uses the same
disk-partitioned bucket approach as predict_test.py's write_grouped for the
same memory-safety reasons (see that module's docstring).
"""
import os
import polars as pl

FEAT_DIR = "D:/ml_amazon_work/features"
TRAIN_COMBOS = [("India", "s2"), ("India", "s3"), ("US", "s2"), ("US", "s3")]
N_BUCKETS = 32
K_VALUES = [5, 10, 15, 20, 30, 50, 75]
PART_DIR = "D:/ml_amazon_work/rank_parts"

PROXY_SRC_COLS = ["name_ratio", "name_tsr", "name_tsetr", "addr_ratio", "addr_tsr"]


def proxy_expr():
    return pl.max_horizontal(*PROXY_SRC_COLS).alias("proxy")


def partition_combo(country, other, file_idx_start):
    lf = pl.scan_parquet(f"{FEAT_DIR}/train_{country}_{other}/*.parquet").select(
        "source1_entity_id", "entity_id", "is_match", *PROXY_SRC_COLS
    ).with_columns(proxy_expr()).select("source1_entity_id", "entity_id", "is_match", "proxy")

    file_idx = file_idx_start
    for batch in lf.collect_batches(chunk_size=1_000_000):
        if batch.height == 0:
            continue
        b = batch["source1_entity_id"].hash(seed=7) % N_BUCKETS
        batch = batch.with_columns(b.alias("_b"))
        for bucket_id, sub in batch.partition_by("_b", as_dict=True).items():
            bb = bucket_id[0] if isinstance(bucket_id, tuple) else bucket_id
            sub.drop("_b").write_parquet(f"{PART_DIR}/b{bb}_{file_idx:06d}.parquet")
        file_idx += 1
    return file_idx


def main():
    os.makedirs(PART_DIR, exist_ok=True)
    for f in os.listdir(PART_DIR):
        os.remove(os.path.join(PART_DIR, f))

    file_idx = 0
    for country, other in TRAIN_COMBOS:
        file_idx = partition_combo(country, other, file_idx)
        print(f"partitioned {country}/{other} (file_idx now {file_idx})", flush=True)

    total_pos = 0
    total_cand = 0
    pos_at_k = {k: 0 for k in K_VALUES}
    cand_at_k = {k: 0 for k in K_VALUES}
    for b in range(N_BUCKETS):
        files = [f for f in os.listdir(PART_DIR) if f.startswith(f"b{b}_")]
        if not files:
            continue
        df = pl.concat([pl.read_parquet(f"{PART_DIR}/{f}") for f in files])
        df = df.with_columns(
            pl.col("proxy").rank(method="ordinal", descending=True).over("source1_entity_id").alias("rk")
        )
        total_pos += int(df["is_match"].sum())
        total_cand += df.height
        for k in K_VALUES:
            sub = df.filter(pl.col("rk") <= k)
            pos_at_k[k] += int(sub["is_match"].sum())
            cand_at_k[k] += sub.height
        print(f"  bucket {b}/{N_BUCKETS} done, rows={df.height}", flush=True)

    print(f"\ntotal candidates={total_cand} total true positives={total_pos}", flush=True)
    for k in K_VALUES:
        print(
            f"K={k:3d}: recall_retained={pos_at_k[k] / total_pos:.4f} "
            f"candidates_kept={cand_at_k[k]} ({100 * cand_at_k[k] / total_cand:.1f}% of blocked)",
            flush=True,
        )


if __name__ == "__main__":
    main()
