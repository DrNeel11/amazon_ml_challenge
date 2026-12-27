"""Borderline rescue on top of H (stage2_xo.json).

H keeps pairs with prob >= 0.75. Missed true copies sit mostly in 0.2-0.75.
A small second model sees only those borderline candidates with extra
evidence H compresses away: both XLM-R scores separately and their
disagreement, and record-side exclusivity measured with H's own probability
(best other S1 claimant, number of claimants above 0.5).

H's probabilities are out-of-sample only on validation entities, so the
rescue model is trained 2-fold across validation halves (by entity) and every
validation row gets an out-of-fold rescue score. Result = H plus the
borderline candidates whose rescue score clears t, one-owner reapplied.

  python exp_rescue.py
"""
import time

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from cross_encoder import ce_fold
from exp_card import sim_scores
from exp_ce import ce_context, ce_feats
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import macro_f_beta, one_owner, to_x

T0 = time.time()
K = ["source1_entity_id", "entity_id"]
LO, HI = 0.2, 0.75


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def rescue_extra(df):
    """Needs columns xl, xl1, prob (H) over ALL candidate pairs of the split."""
    df = df.with_columns(
        (pl.col("xl") - pl.col("xl1")).abs().cast(pl.Float32).alias("xl_dis"),
        pl.min_horizontal("xl", "xl1").cast(pl.Float32).alias("xl_min"),
        pl.max_horizontal("xl", "xl1").cast(pl.Float32).alias("xl_max"))
    # record-side exclusivity with H's probability
    top2 = df.group_by("entity_id").agg(
        pl.col("prob").max().alias("_p1st"),
        pl.col("prob").sort(descending=True).get(1, null_on_oob=True).fill_null(0.0).alias("_p2nd"),
        (pl.col("prob") >= 0.5).sum().alias("_n50"))
    df = df.join(top2, on="entity_id", how="left").with_columns(
        pl.when(pl.col("prob") >= pl.col("_p1st")).then(pl.col("_p2nd")).otherwise(pl.col("_p1st")).cast(pl.Float32).alias("rev_best"),
        (pl.col("_n50") - (pl.col("prob") >= 0.5).cast(pl.UInt32)).cast(pl.Float32).alias("rev_n50"),
    ).drop("_p1st", "_p2nd", "_n50")
    # entity-side: how many H matches it already has, and from which source
    acc = (pl.col("prob") >= HI)
    src3 = pl.col("entity_id").str.starts_with("S3")
    df = df.with_columns(
        acc.sum().over("source1_entity_id").cast(pl.Float32).alias("h_n"),
        (acc & src3).sum().over("source1_entity_id").cast(pl.Float32).alias("h_n3"),
        (acc & ~src3).sum().over("source1_entity_id").cast(pl.Float32).alias("h_n2"),
        src3.cast(pl.Float32).alias("is_s3_c"))
    return df


RESCUE_FEATS = None


def main():
    global RESCUE_FEATS
    sc = sim_scores()
    cols = K + ["is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    val = pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols)
    val = (val.join(pl.read_parquet(f"{WORK}/xl_pool.parquet").rename({"ce": "xl"}), on=K, how="left")
              .join(pl.read_parquet(f"{WORK}/xl1_pool.parquet").rename({"ce": "xl1"}), on=K, how="left")
              .with_columns(((pl.col("xl") + pl.col("xl1")) / 2).cast(pl.Float32).alias("xo")))
    val = val.join(sc.select(K + ["prob"]), on=K, how="inner")  # 19%-dropped owners removed like in the sim
    # rival / CE context as H saw them (over the whole simulated pool)
    ctx = rival_features(sc.select(K).join(pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=K + ["p1"]).vstack(
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=K + ["p1"])), on=K, how="left"))
    val = val.join(ctx.select(K + RIVAL_COLS), on=K, how="left").with_columns(ce_context(["xo"]))
    val = rescue_extra(val)
    RESCUE_FEATS = STAGE2_FEATURES + ce_feats(["xo"]) + ["prob", "xl", "xl1", "xl_dis", "xl_min", "xl_max",
                                                         "rev_best", "rev_n50", "h_n", "h_n2", "h_n3", "is_s3_c"]
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)

    h = one_owner(sc.filter(pl.col("prob") >= HI))
    h_val = h.filter("is_val").select(K + ["is_match", "prob"])
    f_h = macro_f_beta(tv, h_val)
    owned_ids = h.select("entity_id")
    border = val.filter((pl.col("prob") >= LO) & (pl.col("prob") < HI)).join(owned_ids, on="entity_id", how="anti")
    y = border["is_match"].to_numpy()
    log(f"H val F0.5 {f_h:.5f}; borderline candidates {border.height}, true share {y.mean():.3f}")
    half = (border["source1_entity_id"].hash(seed=5) % 2).to_numpy()
    X = to_x(border, RESCUE_FEATS)
    oof = np.zeros(len(y), np.float32)
    for f in (0, 1):
        m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
                              tree_method="hist", device="cuda")
        m.fit(X[half != f], y[half != f])
        oof[half == f] = m.predict_proba(X[half == f])[:, 1]
    from sklearn.metrics import roc_auc_score
    log(f"borderline AUC: H prob {roc_auc_score(y, border['prob'].to_numpy()):.4f}  rescue model {roc_auc_score(y, oof):.4f}")
    border = border.with_columns(pl.Series("rescue", oof))
    ids_half = [tv.filter((pl.col("source1_entity_id").hash(seed=5) % 2) == f) for f in (0, 1)]
    for t in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        add = one_owner(border.filter(pl.col("rescue") >= t).select(K + ["is_match", "rescue"]).rename({"rescue": "prob"}))
        pred = pl.concat([h_val, add.select(h_val.columns)])
        per = [macro_f_beta(ids, pred.join(ids.select("source1_entity_id"), on="source1_entity_id", how="semi")) -
               macro_f_beta(ids, h_val.join(ids.select("source1_entity_id"), on="source1_entity_id", how="semi")) for ids in ids_half]
        log(f"t={t:.2f}: added {add.height} (precision {add['is_match'].mean() if add.height else 0:.3f})  "
            f"F0.5 {macro_f_beta(tv, pred):.5f} ({macro_f_beta(tv, pred) - f_h:+.5f})  per half {per[0]:+.5f} {per[1]:+.5f}")


if __name__ == "__main__":
    main()
