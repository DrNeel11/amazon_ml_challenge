"""Identity propagation through a confident cross-source anchor.

For a very confident match S1 -> a (a in S2 or S3), find a's nearest record b
in the OTHER source (TF-IDF "all" view). Rescue S1 -> b when a and b are
reciprocal nearest neighbours, their names and addresses agree strongly, the
pair (S1, b) was never a candidate, and b is not matched to anyone.

  python anchor_bridge.py eval   # precision + F0.5 on the test-like simulation (L = d12 + expected F0.5)
  python anchor_bridge.py test   # rescued test pairs -> <WORK>/bridge_test.parquet
"""
import os
import sys
import time

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from config import GT, PP, WORK
from tfidf_blocking import VIEWS, build_matrix, build_vocab
from tfidf_candidates import MAX_DF, parallel_topk, split_countries

T0 = time.time()
K = ["source1_entity_id", "entity_id"]
ANCHOR_P = float(os.environ.get("BR_ANCHOR", "0.99"))


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def top1(A, B, tag):
    """Row-wise best column of A @ B.T via the pipeline's chunked parallel top-k."""
    r, c = parallel_topk(A, B.T.tocsr(), 1, tag)
    best = np.full(A.shape[0], -1, np.int64)
    best[np.asarray(r)] = np.asarray(c)
    return best


def bridges(split, anchors):
    """anchors: DataFrame source1_entity_id, entity_id (confident matches) with country."""
    out = []
    for c in split_countries(split):
        an = anchors.filter(pl.col("country") == c)
        if an.height == 0:
            continue
        corpus = {s: pl.scan_parquet(f"{PP}/{split}_{s}/*.parquet").filter(pl.col("country") == c) for s in ("s2", "s3")}
        vocab = build_vocab(VIEWS["all"], [corpus["s2"], corpus["s3"]], MAX_DF)
        mats = {s: build_matrix(VIEWS["all"], corpus[s], *vocab) for s in ("s2", "s3")}
        for src, other in (("s2", "s3"), ("s3", "s2")):
            ids_a, Ma = mats[src]
            ids_b, Mb = mats[other]
            a_rows = an.filter(pl.col("entity_id").str.starts_with(src.upper()))
            pos = pl.DataFrame({"entity_id": ids_a, "ia": np.arange(len(ids_a))}).join(a_rows, on="entity_id", how="inner")
            if pos.height == 0:
                continue
            ia = pos["ia"].to_numpy()
            jb = top1(Ma[ia], Mb, f"br_{split}_{c}_{src}")
            ok = jb >= 0
            ub = np.unique(jb[ok])
            back_u = top1(Mb[ub], Ma, f"brb_{split}_{c}_{src}")
            back = dict(zip(ub.tolist(), back_u.tolist()))
            recip = np.array([ok[i] and back.get(int(jb[i]), -2) == ia[i] for i in range(len(ia))])
            d = pos.filter(pl.Series(recip))
            b_ids = ids_b.gather(jb[recip])
            out.append(d.select("source1_entity_id", pl.col("entity_id").alias("anchor"), "country")
                        .with_columns(b_ids.alias("entity_id")))
            log(f"{split}/{c} {src}->{other}: anchors {len(ia)}, reciprocal {d.height}")
    res = pl.concat(out)
    # name / address agreement between anchor and bridged record (raw text)
    txt = pl.concat([pl.scan_parquet(f"{PP}/{split}_{s}/*.parquet").select(
        "entity_id", pl.col("name_clean").fill_null(""), pl.col("addr_clean").fill_null("")) for s in ("s2", "s3")]).collect()
    res = (res.join(txt.rename({"entity_id": "anchor", "name_clean": "na", "addr_clean": "aa"}), on="anchor", how="left")
              .join(txt.rename({"name_clean": "nb", "addr_clean": "ab"}), on="entity_id", how="left"))
    res = res.with_columns(
        pl.Series("name_ts", process.cpdist(res["na"].to_list(), res["nb"].to_list(), scorer=fuzz.token_set_ratio, workers=-1)),
        pl.Series("addr_ts", process.cpdist(res["aa"].to_list(), res["ab"].to_list(), scorer=fuzz.token_set_ratio, workers=-1)))
    return res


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
    ctry = pl.scan_parquet(f"{PP}/train_s1/*.parquet").select(pl.col("entity_id").alias("source1_entity_id"), "country").collect()
    anchors = L.filter(pl.col("prob") >= ANCHOR_P).select(K).join(ctry, on="source1_entity_id")
    r = bridges("train", anchors)
    r = r.join(sc.select(K), on=K, how="anti").join(L_all.select("entity_id"), on="entity_id", how="anti")
    gt = (pl.read_csv(GT, separator="\t", infer_schema_length=0)
            .with_columns(pl.col("matched_entity_ids").fill_null("").str.split(","))
            .explode("matched_entity_ids").rename({"matched_entity_ids": "entity_id"})
            .filter(pl.col("entity_id") != "").with_columns(pl.lit(1, pl.Int8).alias("is_match")))
    r = r.join(gt, on=K, how="left").with_columns(pl.col("is_match").fill_null(0)).unique(subset=K)
    log(f"L {f_l:.5f}; bridge candidates (never retrieved, unclaimed) {r.height}, precision {r['is_match'].mean():.4f}")
    for nt, at in ((80, 80), (90, 80), (90, 90), (95, 90), (95, 95)):
        add = r.filter((pl.col("name_ts") >= nt) & (pl.col("addr_ts") >= at))
        add = add.unique(subset="entity_id", keep="first")
        pred = pl.concat([L.select(K + [pl.col("is_match").cast(pl.Int8)]), add.select(K + ["is_match"])])
        f = macro_f_beta(tv, pred)
        log(f"name>={nt} addr>={at}: {add.height} added, precision {add['is_match'].mean() if add.height else 0:.4f}  F0.5 {f:.5f} ({f - f_l:+.5f})")


def cmd_test():
    from exp_ef import ef_select
    from train_model import one_owner
    s = pl.read_parquet(f"{WORK}/test_scored_xo_d12.parquet")
    L = ef_select(one_owner(s.filter(pl.col("prob") >= 0.02).select(K + ["prob", "country"])), "prob")
    anchors = L.filter(pl.col("prob") >= ANCHOR_P).select(K + ["country"])
    r = bridges("test", anchors)
    r = r.join(s.select(K), on=K, how="anti").join(L.select("entity_id"), on="entity_id", how="anti")
    r.write_parquet(f"{WORK}/bridge_test.parquet")
    log("bridge test candidates", r.height)


if __name__ == "__main__":
    {"eval": cmd_eval, "test": cmd_test}[sys.argv[1]]()
