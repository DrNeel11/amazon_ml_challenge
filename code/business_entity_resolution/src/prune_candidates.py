"""Prune every combo's blocked+featured candidates down to the top-K per S1
entity by a cheap proxy score, before either training or inference.

Rationale: the challenge explicitly ranks a smaller per-entity candidate set
higher (beyond the F_0.5 leaderboard score itself), and analyze_pruning.py
measured — directly, from labeled train data, not a sampled estimate — that
K=15 keeps 98.5% of the true-match recall blocking already found while
keeping only 13.3% of the blocked candidate volume. Pruning happens on the
proxy score alone (max of the raw character/token similarity ratios), never
on the trained model's own probability, so candidate_pairs.tsv keeps a
meaning distinct from matching_results.tsv (a pre-model blocking/ranking
decision, not the model's output re-filtered).

Both train and test candidates are pruned the same way so the classifier is
trained on the same candidate distribution it will score at inference.
"""
import os
import polars as pl

FEAT_DIR = "D:/ml_amazon_work/features"
PRUNED_DIR = "D:/ml_amazon_work/pruned_features"
N_BUCKETS = 32
K = 15
PART_DIR = "D:/ml_amazon_work/prune_parts"

PROXY_SRC_COLS = ["name_ratio", "name_tsr", "name_tsetr", "addr_ratio", "addr_tsr"]

SPLIT_COMBOS = {
    "train": [("India", "s2"), ("India", "s3"), ("US", "s2"), ("US", "s3")],
    "test": [("India", "s2"), ("India", "s3"), ("US", "s2"), ("US", "s3"), ("France", "s2"), ("France", "s3")],
}


def proxy_expr():
    return pl.max_horizontal(*PROXY_SRC_COLS).alias("proxy")


def clear_dir(d):
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))


def prune_combo(split, country, other):
    d = f"{FEAT_DIR}/{split}_{country}_{other}"
    lf = pl.scan_parquet(f"{d}/*.parquet").with_columns(proxy_expr())
    cols = lf.columns

    clear_dir(PART_DIR)
    file_idx = 0
    for batch in lf.collect_batches(chunk_size=1_000_000):
        if batch.height == 0:
            continue
        b = batch["source1_entity_id"].hash(seed=7) % N_BUCKETS
        batch = batch.with_columns(b.alias("_b"))
        for bucket_id, sub in batch.partition_by("_b", as_dict=True).items():
            bb = bucket_id[0] if isinstance(bucket_id, tuple) else bucket_id
            sub.drop("_b").write_parquet(f"{PART_DIR}/b{bb}_{file_idx:06d}.parquet")
        file_idx += 1

    out_dir = f"{PRUNED_DIR}/{split}_{country}_{other}"
    clear_dir(out_dir)
    n_kept = 0
    for b in range(N_BUCKETS):
        files = [f for f in os.listdir(PART_DIR) if f.startswith(f"b{b}_")]
        if not files:
            continue
        df = pl.concat([pl.read_parquet(f"{PART_DIR}/{f}") for f in files])
        df = df.with_columns(
            pl.col("proxy").rank(method="ordinal", descending=True).over("source1_entity_id").alias("rk")
        )
        kept = df.filter(pl.col("rk") <= K).select(cols)
        kept.write_parquet(f"{out_dir}/part-{b:04d}.parquet")
        n_kept += kept.height
    print(f"[{split}/{country}/{other}] pruned to {n_kept} rows", flush=True)


if __name__ == "__main__":
    for split, combos in SPLIT_COMBOS.items():
        for country, other in combos:
            prune_combo(split, country, other)
