"""Offline India/US improvement experiments on the cached stage-2 frames.

Evaluator = the test-like simulation that matched the leaderboard (India/US
~0.987): rival features and the one-owner rule computed over ALL train+val S1
entities with 19% of owners dropped (test has more unowned records), scored
on the validation entities. Stage-2 models are trained 2-fold on the train
entities so every pool row gets an out-of-fold probability.
"""
import os
import sys
import time

import numpy as np
import polars as pl
import xgboost as xgb

from config import PP, WORK
from stage2 import RIVAL_COLS, STAGE2_FEATURES, _group_stats, rival_features
from train_model import macro_f_beta, one_owner, to_x

ABSENT = 0.19
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def model(seed=0, n=2000):
    return xgb.XGBClassifier(n_estimators=n, max_depth=10, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                             eval_metric="aucpr", tree_method="hist", device="cuda", random_state=seed)


def claim_features(df):
    """Record-side claim structure: this S1's share of all claim mass on the
    record, number of confident claimants, and per-source sibling counts."""
    df = df.with_columns(
        (pl.col("p1") / pl.col("p1").sum().over("entity_id")).cast(pl.Float32).alias("claim_share"),
        (pl.col("p1") >= 0.5).sum().over("entity_id").cast(pl.Float32).alias("n_conf_claim"),
        pl.col("entity_id").str.slice(0, 2).alias("_src"),
    )
    df = df.with_columns(
        ((pl.col("p1") >= 0.5).sum().over(["source1_entity_id", "_src"]) - (pl.col("p1") >= 0.5).cast(pl.Int32))
        .cast(pl.Float32).alias("n_conf_same_src"),
        pl.len().over(["source1_entity_id", "_src"]).cast(pl.Float32).alias("n_cand_same_src"),
    ).drop("_src")
    return df


EXTRA = ["claim_share", "n_conf_claim", "n_conf_same_src", "n_cand_same_src"]

RANK_BASE = ["addr_tset", "addr_partial", "cos_addr", "name_tset", "core_tset", "cos_all", "digit_jac"]
RANK_COLS = [f"rrk_{c}" for c in RANK_BASE] + [f"rgap_{c}" for c in RANK_BASE] + ["rec_brand"]


def record_rank_features(df, brand_ids):
    """Among all S1 entities claiming the same record: this entity's rank and
    gap to the best claimant on each address / name similarity. A brand-named
    record (invented single word, 98% real copies) belongs to the claimant
    with the best address, not the best name."""
    out = []
    for c in RANK_BASE:
        out.append((pl.col(c).rank("min", descending=True).over("entity_id")).cast(pl.Float32).alias(f"rrk_{c}"))
        out.append((pl.col(c).max().over("entity_id") - pl.col(c)).cast(pl.Float32).alias(f"rgap_{c}"))
    df = df.with_columns(out)
    return df.join(brand_ids, on="entity_id", how="left").with_columns(pl.col("rec_brand").fill_null(0.0).cast(pl.Float32))


def copy_count_prior():
    """P(an entity has n copies in a source), from the train ground truth:
    returns {src: [P(0), P(1), ...]}."""
    from config import GT
    gt = pl.read_csv(GT, separator="	", infer_schema_length=0).with_columns(
        pl.col("matched_entity_ids").fill_null("").str.split(",").list.eval(pl.element().filter(pl.element() != "")).alias("m"))
    out = {}
    for src in ("S2", "S3"):
        n = gt.select(pl.col("m").list.eval(pl.element().str.starts_with(src).cast(pl.Int32)).list.sum().alias("n"))["n"]
        cnt = np.bincount(n.to_numpy(), minlength=12).astype(float) + 1.0
        out[src] = cnt / cnt.sum()
    return out


COUNT_COLS = ["cnt_lr", "cnt_lr_share", "cnt_lr_rank", "cnt_lr_best_other", "n_conf_src_other_min"]


def count_features(df, prior):
    """Twin resolution by copy counts. For each claimant S1 of a record, with
    n = its confident copies already in the record's source (excluding this
    record), cnt_lr = P(n+1)/P(n): how plausible one more copy is. An
    ambiguous record belongs more likely to the twin still short of copies."""
    src = df["entity_id"].str.slice(0, 2).to_numpy()
    n = df["n_conf_same_src"].to_numpy().astype(int).clip(0, 10)
    lr = np.where(src == "S2", prior["S2"][n + 1] / prior["S2"][n], prior["S3"][n + 1] / prior["S3"][n]).astype(np.float32)
    df = df.with_columns(pl.Series("cnt_lr", lr))
    return df.with_columns(
        (pl.col("cnt_lr") / pl.col("cnt_lr").sum().over("entity_id")).cast(pl.Float32).alias("cnt_lr_share"),
        pl.col("cnt_lr").rank("min", descending=True).over("entity_id").cast(pl.Float32).alias("cnt_lr_rank"),
        ((pl.col("cnt_lr").sum().over("entity_id") - pl.col("cnt_lr")) / (pl.len().over("entity_id") - 1).clip(1, None))
        .cast(pl.Float32).alias("cnt_lr_best_other"),
        ((pl.col("n_conf_same_src").sum().over("entity_id") - pl.col("n_conf_same_src")) / (pl.len().over("entity_id") - 1).clip(1, None))
        .cast(pl.Float32).alias("n_conf_src_other_min"),
    )


def brand_ids():
    from segment import s1_name_counts
    vocab = {k for k, v in s1_name_counts([f"{PP}/train_s1/*.parquet", f"{PP}/test_s1/*.parquet"]).items() if v >= 2}
    rec = pl.concat([pl.scan_parquet(f"{PP}/{sp}_{s}/*.parquet").select("entity_id", "name_clean")
                     for sp in ("train", "test") for s in ("s2", "s3")]).collect()
    toks = rec["name_clean"].fill_null("").str.split(" ").to_list()
    flag = [float(len(t) == 1 and len(t[0]) >= 6 and t[0].isalpha() and t[0] not in vocab) for t in toks]
    return pl.DataFrame({"entity_id": rec["entity_id"], "rec_brand": flag})


def main():
    cols = ["source1_entity_id", "entity_id", "is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    tr = pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val"))
    va = pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val"))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    noaddr = pl.concat([
        pl.scan_parquet(f"{PP}/train_{s}/*.parquet").select("entity_id", (pl.col("addr_clean").fill_null("") == "").alias("noaddr"))
        for s in ("s2", "s3")
    ]).collect()
    pool = pl.concat([tr, va])
    keep = (pool["source1_entity_id"].hash(seed=99) % 10000) >= int(ABSENT * 10000)
    pool = claim_features(rival_features(pool.filter(keep))).join(noaddr, on="entity_id", how="left")
    pool = record_rank_features(pool, brand_ids())
    pool = count_features(pool, copy_count_prior())
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= int(ABSENT * 10000))
    fold = (pool["source1_entity_id"].hash(seed=77) % 2).to_numpy()
    is_val = pool["is_val"].to_numpy()
    y = pool["is_match"].to_numpy()
    log(f"pool rows {pool.height}, val entities {tv.height}")

    def oof(feats, seeds=(0,)):
        X = to_x(pool, feats)
        p = np.zeros(len(y), np.float32)
        for s in seeds:
            for f in (0, 1):
                trn = (~is_val) & (fold == f)
                m = model(s).fit(X[trn], y[trn])
                other = (~is_val) & (fold != f)
                p[other] += m.predict_proba(X[other])[:, 1] / len(seeds)
                p[is_val] += m.predict_proba(X[is_val])[:, 1] / (2 * len(seeds))
        return p

    def evaluate(p, tag, split_noaddr=False):
        sc = pool.select("source1_entity_id", "entity_id", "is_match", "is_val", "noaddr").with_columns(pl.Series("prob", p))
        best = (0, None)
        grid = np.round(np.arange(0.45, 0.91, 0.05), 3)
        for t in grid:
            for tn in (grid if split_noaddr else [t]):
                thr = pl.when(pl.col("noaddr")).then(tn).otherwise(t)
                f = macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= thr)).filter("is_val"))
                if f > best[0]:
                    best = (f, (t, tn))
        log(f"{tag}: F0.5={best[0]:.5f} @ addr t={best[1][0]:.2f} noaddr t={best[1][1]:.2f}")
        return best

    base_feats = STAGE2_FEATURES
    which = sys.argv[1:] or ["E1", "E2", "E3", "E4", "E5"]
    if "E1" in which or "E2" in which:
        p_base = oof(base_feats)
        evaluate(p_base, "E1 stage-2 trained on test-like pool")
        evaluate(p_base, "E2 + separate name-only threshold", split_noaddr=True)
    if "E3" in which:
        evaluate(oof(base_feats + EXTRA), "E3 + claim features", split_noaddr=True)
    if "E4" in which:
        evaluate(oof(base_feats + EXTRA, seeds=(0, 1, 2)), "E4 + 3-seed ensemble", split_noaddr=True)
    if "E6" in which:
        evaluate(oof(base_feats + EXTRA + RANK_COLS + COUNT_COLS), "E6 + copy-count twin resolution", split_noaddr=True)
    if "E5" in which:
        evaluate(oof(base_feats + EXTRA + RANK_COLS), "E5 + record-side ranks + brand flag", split_noaddr=True)
    log("DONE")


if __name__ == "__main__":
    main()
