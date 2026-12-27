"""Deterministic high-precision rescue of pairs that retrieval missed.

The retrieval oracle showed ~1% of true pairs never reach stage 2 (worth
+0.003 F0.5 on the simulation). This adds only pairs linked by an exact,
unique key and bypasses the model chain:

  K1  same sorted name words (legal forms dropped) + identical cleaned address
  K2  same sorted name words + identical set of address numbers (non-empty)

A pair is rescued only if its key is unique among the country's S1 entities
AND unique among the target source's records, the pair is not already a
candidate, and the record is not already matched to another S1 entity.

  python rescue_keys.py eval    # precision + F0.5 on the test-like simulation (L = d12 + expected F0.5)
  python rescue_keys.py test    # rescued test pairs -> <WORK>/rescue_test.parquet
"""
import sys

import polars as pl

from config import GT, PP, WORK

KEYS = [k.strip() for k in (sys.argv[2] if len(sys.argv) > 2 else "k1,k2").split(",")]


def records(split, src):
    nt = pl.col("name_tokens").list.sort().list.join(" ")
    return (pl.scan_parquet(f"{PP}/{split}_{src}/*.parquet")
              .select("entity_id", "country", nt.alias("nt"), pl.col("addr_clean").fill_null("").alias("addr"),
                      pl.col("digit_tokens").list.sort().list.join(" ").alias("dig"))
              .filter(pl.col("nt").str.len_chars() >= 3)
              .with_columns(pl.when(pl.col("addr") != "").then(pl.concat_str(["nt", "addr"], separator="|")).alias("k1"),
                            pl.when(pl.col("dig") != "").then(pl.concat_str(["nt", "dig"], separator="|")).alias("k2"))
              .collect())


def unique_on(df, k):
    d = df.filter(pl.col(k).is_not_null())
    return d.filter(pl.len().over(["country", k]) == 1).select("entity_id", "country", k)


def rescue_pairs(split):
    s1 = records(split, "s1")
    out = []
    for src in ("s2", "s3"):
        rec = records(split, src)
        for k in KEYS:
            a = unique_on(s1, k).rename({"entity_id": "source1_entity_id"})
            b = unique_on(rec, k)
            out.append(a.join(b, on=["country", k]).select("source1_entity_id", "entity_id", "country").with_columns(pl.lit(k).alias("key")))
    r = pl.concat(out)
    return r.group_by(["source1_entity_id", "entity_id", "country"]).agg(pl.col("key").sort().str.join("+"))


def cmd_eval():
    from exp_card import sim_scores
    from exp_ef import ef_select
    from train_model import macro_f_beta, one_owner
    sc = sim_scores()
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    owned = one_owner(sc.filter(pl.col("prob") >= 0.02))
    L_all = ef_select(owned, "prob")
    L = L_all.filter("is_val")
    f_l = macro_f_beta(tv, L)
    gt = (pl.read_csv(GT, separator="\t", infer_schema_length=0)
            .with_columns(pl.col("matched_entity_ids").fill_null("").str.split(","))
            .explode("matched_entity_ids").rename({"matched_entity_ids": "entity_id"})
            .filter(pl.col("entity_id") != "").with_columns(pl.lit(1, pl.Int8).alias("is_match")))
    r = rescue_pairs("train").join(tv.select("source1_entity_id"), on="source1_entity_id", how="semi")
    r = r.join(sc.select(["source1_entity_id", "entity_id"]), on=["source1_entity_id", "entity_id"], how="anti")  # never retrieved
    r = r.join(L_all.select("entity_id"), on="entity_id", how="anti")  # record not matched to anyone
    r = r.join(gt, on=["source1_entity_id", "entity_id"], how="left").with_columns(pl.col("is_match").fill_null(0))
    print(f"L: {f_l:.5f}", flush=True)
    for key, g in r.group_by("key"):
        print(f"  key {key[0]}: {g.height} rescued, precision {g['is_match'].mean():.4f}", flush=True)
    for keyset in (["k1"], ["k1", "k2"]):
        add = r.filter(pl.col("key").str.split("+").list.eval(pl.element().is_in(keyset)).list.any())
        pred = pl.concat([L.select("source1_entity_id", "entity_id", pl.col("is_match").cast(pl.Int8)),
                          add.select("source1_entity_id", "entity_id", "is_match")])
        f = macro_f_beta(tv, pred)
        print(f"L + rescue {'+'.join(keyset)}: {add.height} pairs (precision {add['is_match'].mean():.4f})  F0.5 {f:.5f} ({f - f_l:+.5f})", flush=True)


def cmd_test():
    r = rescue_pairs("test")
    r.write_parquet(f"{WORK}/rescue_test.parquet")
    print("rescue test pairs", r.height, r.group_by(["country", "key"]).len().sort(["country", "key"]).rows(), flush=True)


if __name__ == "__main__":
    {"eval": cmd_eval, "test": cmd_test}[sys.argv[1]]()
