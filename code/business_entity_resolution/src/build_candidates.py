"""Generate blocking candidate pairs for every (split, country, other_source)
combination and sink them to parquet under D:/ml_amazon_work/candidates/.

Fixed blocking params (chosen from the India/US recall sweep in
eval_blocking.py — name_cap=100/addr_cap=300 lands near the middle of the
recall-vs-volume curve for both countries without blowing candidate volume
past what this machine's RAM can carry through feature computation):
  name token cap=100, addr token cap=300, digit token (len>=5) cap=50.
"""
import time, os, sys
import polars as pl
from blocking import (
    token_blacklist,
    addr_token_blacklist,
    digit_blacklist,
    build_candidates_for_country,
)

PP = "D:/ml_amazon_work/pp"
OUT = "D:/ml_amazon_work/candidates"
NAME_CAP, ADDR_CAP, DIGIT_CAP = 100, 300, 50

SPLIT_COUNTRIES = {
    "train": ["India", "US"],
    "test": ["India", "US", "France"],
}


def run(split):
    s1_all = pl.scan_parquet(f"{PP}/{split}_s1/*.parquet")
    s2_all = pl.scan_parquet(f"{PP}/{split}_s2/*.parquet")
    s3_all = pl.scan_parquet(f"{PP}/{split}_s3/*.parquet")
    for country in SPLIT_COUNTRIES[split]:
        s1 = s1_all.filter(pl.col("country") == country)
        s2 = s2_all.filter(pl.col("country") == country)
        s3 = s3_all.filter(pl.col("country") == country)

        t0 = time.time()
        nbl = token_blacklist([s1, s2, s3], max_df=NAME_CAP)
        abl = addr_token_blacklist([s1, s2, s3], max_df=ADDR_CAP)
        dbl = digit_blacklist([s1, s2, s3], min_len=5, max_df=DIGIT_CAP)
        print(f"[{split}/{country}] blacklists name={len(nbl)} addr={len(abl)} digit={len(dbl)} ({time.time()-t0:.1f}s)", flush=True)

        out_dir = f"{OUT}/{split}_{country}"
        os.makedirs(out_dir, exist_ok=True)

        for other_lf, other_name in [(s2, "s2"), (s3, "s3")]:
            t0 = time.time()
            path = f"{out_dir}/{other_name}.parquet"
            build_candidates_for_country(s1, other_lf, nbl, abl, dbl).sink_parquet(path)
            n = pl.scan_parquet(path).select(pl.len()).collect().item()
            print(f"[{split}/{country}] s1-{other_name} candidates={n} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    splits = sys.argv[1:] if len(sys.argv) > 1 else ["train", "test"]
    for split in splits:
        run(split)
