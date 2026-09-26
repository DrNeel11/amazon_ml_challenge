import polars as pl

base = "dataset"

gt = pl.read_csv(f"{base}/train/train_ground_truth.tsv", separator="\t", infer_schema_length=0)
s1_train = pl.read_csv(f"{base}/train/train_source1.tsv", separator="\t", infer_schema_length=0)
s2_train = pl.read_csv(f"{base}/train/train_source2.tsv", separator="\t", infer_schema_length=0)
s3_train = pl.read_csv(f"{base}/train/train_source3.tsv", separator="\t", infer_schema_length=0)

print("s1_train rows", s1_train.height, "unique ids", s1_train["entity_id"].n_unique())
print("gt rows", gt.height, "unique s1", gt["source1_entity_id"].n_unique())
print("s2_train rows", s2_train.height, "unique ids", s2_train["entity_id"].n_unique())
print("s3_train rows", s3_train.height, "unique ids", s3_train["entity_id"].n_unique())

# match count distribution
match_counts = gt.with_columns(
    pl.when(pl.col("matched_entity_ids").is_null() | (pl.col("matched_entity_ids") == ""))
    .then(0)
    .otherwise(pl.col("matched_entity_ids").str.split(",").list.len())
    .alias("n_matches")
)
print(match_counts["n_matches"].describe())
print("singleton frac:", (match_counts["n_matches"] == 0).sum() / match_counts.height)

dist = match_counts.group_by("n_matches").len().sort("n_matches")
print(dist.head(20))

print("country dist s1_train:")
print(s1_train.group_by("country").len())
print("country dist s2_train:")
print(s2_train.group_by("country").len())
print("country dist s3_train:")
print(s3_train.group_by("country").len())

# null/empty address counts
for name, df in [("s1", s1_train), ("s2", s2_train), ("s3", s3_train)]:
    n_empty_addr = df.filter((pl.col("business_address").is_null()) | (pl.col("business_address") == "")).height
    n_empty_name = df.filter((pl.col("business_name").is_null()) | (pl.col("business_name") == "")).height
    print(name, "empty addr", n_empty_addr, "empty name", n_empty_name)
