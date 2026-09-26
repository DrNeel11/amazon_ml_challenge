import polars as pl

base = "dataset/test"
s1 = pl.read_csv(f"{base}/test_source1.tsv", separator="\t", infer_schema_length=0)
s2 = pl.read_csv(f"{base}/test_source2.tsv", separator="\t", infer_schema_length=0)
s3 = pl.read_csv(f"{base}/test_source3.tsv", separator="\t", infer_schema_length=0)

for name, df in [("s1", s1), ("s2", s2), ("s3", s3)]:
    print(name, "rows", df.height, "unique", df["entity_id"].n_unique())
    print(df.group_by("country").len())
