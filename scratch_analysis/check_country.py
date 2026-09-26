import polars as pl

base = "dataset/train"
gt = pl.read_csv(f"{base}/train_ground_truth.tsv", separator="\t", infer_schema_length=0)
s1 = pl.read_csv(f"{base}/train_source1.tsv", separator="\t", infer_schema_length=0)
s2 = pl.read_csv(f"{base}/train_source2.tsv", separator="\t", infer_schema_length=0)
s3 = pl.read_csv(f"{base}/train_source3.tsv", separator="\t", infer_schema_length=0)

pairs = gt.filter(pl.col("matched_entity_ids") != "").select(
    "source1_entity_id",
    pl.col("matched_entity_ids").str.split(",").alias("mid")
).explode("mid")
print("total pairs", pairs.height)

s1c = s1.select(pl.col("entity_id").alias("source1_entity_id"), pl.col("country").alias("c1"))
s2c = s2.select(pl.col("entity_id").alias("mid"), pl.col("country").alias("c2"))
s3c = s3.select(pl.col("entity_id").alias("mid"), pl.col("country").alias("c2"))
s23c = pl.concat([s2c, s3c])

j = pairs.join(s1c, on="source1_entity_id", how="left").join(s23c, on="mid", how="left")
mismatch = j.filter(pl.col("c1") != pl.col("c2"))
print("mismatched country pairs:", mismatch.height, "/", j.height)
print(mismatch.head(10))
