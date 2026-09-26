import time, sys, os, gc
import polars as pl
from blocking import (
    token_blacklist,
    addr_token_blacklist,
    digit_blacklist,
    build_candidates_for_country,
)

country = sys.argv[1] if len(sys.argv) > 1 else "India"
name_cap = int(sys.argv[2]) if len(sys.argv) > 2 else 100
addr_cap = int(sys.argv[3]) if len(sys.argv) > 3 else 500
digit_cap = int(sys.argv[4]) if len(sys.argv) > 4 else 50

s1 = pl.scan_parquet("D:/ml_amazon_work/pp/train_s1/*.parquet").filter(pl.col("country") == country)
s2 = pl.scan_parquet("D:/ml_amazon_work/pp/train_s2/*.parquet").filter(pl.col("country") == country)
s3 = pl.scan_parquet("D:/ml_amazon_work/pp/train_s3/*.parquet").filter(pl.col("country") == country)

t0 = time.time()
nbl = token_blacklist([s1, s2, s3], max_df=name_cap)
abl = addr_token_blacklist([s1, s2, s3], max_df=addr_cap)
dbl = digit_blacklist([s1, s2, s3], min_len=5, max_df=digit_cap)
print(f"[{country}] name_cap={name_cap}({len(nbl)}) addr_cap={addr_cap}({len(abl)}) digit_bl={len(dbl)} setup={time.time()-t0:.1f}s", flush=True)

out_dir = f"D:/ml_amazon_work/cand_train_{country}"
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
build_candidates_for_country(s1, s2, nbl, abl, dbl).sink_parquet(f"{out_dir}/s2.parquet")
build_candidates_for_country(s1, s3, nbl, abl, dbl).sink_parquet(f"{out_dir}/s3.parquet")
cand2_h = pl.scan_parquet(f"{out_dir}/s2.parquet").select(pl.len()).collect().item()
cand3_h = pl.scan_parquet(f"{out_dir}/s3.parquet").select(pl.len()).collect().item()
print(f"[{country}] s1-s2 cand={cand2_h} s1-s3 cand={cand3_h} ({time.time()-t0:.1f}s)", flush=True)

n_s1 = s1.select(pl.len()).collect().item()
print(f"[{country}] n_s1={n_s1} avg_cand_per_s1={(cand2_h+cand3_h)/n_s1:.2f}", flush=True)

del s1, s2, s3
gc.collect()

# Sampled recall check: sample SAMPLE_N source1 ids with ground truth, then
# only pull candidate rows for those ids (small join) instead of joining the
# full multi-hundred-million-row candidate table (which OOMs this machine).
SAMPLE_N = 100_000
gt = pl.scan_csv("../../../dataset/train/train_ground_truth.tsv", separator="\t", infer_schema_length=0)
s1_ids_lf = pl.scan_parquet("D:/ml_amazon_work/pp/train_s1/*.parquet").filter(pl.col("country") == country).select("entity_id")
gt_c = gt.join(s1_ids_lf, left_on="source1_entity_id", right_on="entity_id", how="semi").filter(pl.col("matched_entity_ids") != "")
truth_pairs_all = gt_c.select(
    "source1_entity_id", pl.col("matched_entity_ids").str.split(",").alias("mid")
).explode("mid").collect(engine="streaming")
truth_sample = truth_pairs_all.sample(n=min(SAMPLE_N, truth_pairs_all.height), seed=42)
sample_ids = truth_sample["source1_entity_id"].unique().to_list()

cand_all = pl.concat(
    [pl.scan_parquet(f"{out_dir}/s2.parquet"), pl.scan_parquet(f"{out_dir}/s3.parquet")]
).filter(pl.col("source1_entity_id").is_in(sample_ids)).rename({"entity_id": "mid"}).collect(engine="streaming")

found = truth_sample.join(cand_all, on=["source1_entity_id", "mid"], how="semi").height
print(f"[{country}] SAMPLED RECALL = {found}/{truth_sample.height} = {found/truth_sample.height:.4f} (n_s1_sampled={len(sample_ids)})", flush=True)
