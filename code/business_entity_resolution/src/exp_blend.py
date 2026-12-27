"""Blend of the two final stage-2 models on the test-like simulation:
stage2_xl.json (single XLM-R, half the train entities) and stage2_xo.json
(cross-fitted XLM-R pair, all train entities). Each model sees its own
cross-encoder inputs; validation rows only are scored (both models are
out-of-sample there)."""
import time

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from cross_encoder import ce_fold
from exp_ce import ce_context, ce_feats
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import macro_f_beta, one_owner, to_x

T0 = time.time()
K = ["source1_entity_id", "entity_id"]


def main():
    cols = K + ["is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    pool = pl.concat([
        pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val")),
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val")),
    ])
    pool = (pool.join(pl.read_parquet(f"{WORK}/xl_pool.parquet").rename({"ce": "xl"}), on=K, how="left")
                .join(pl.read_parquet(f"{WORK}/xl1_pool.parquet").rename({"ce": "xl1"}), on=K, how="left"))
    pool = pool.with_columns(pl.Series("f", ce_fold(pool["source1_entity_id"]))).with_columns(
        pl.when(pl.col("is_val")).then((pl.col("xl") + pl.col("xl1")) / 2)
          .when(pl.col("f") == 1).then(pl.col("xl")).otherwise(pl.col("xl1")).cast(pl.Float32).alias("xo"))
    pool = rival_features(pool.filter((pool["source1_entity_id"].hash(seed=99) % 10000) >= 1900))
    pool = pool.with_columns(ce_context(["xl"])).with_columns(ce_context(["xo"]))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    probs = {}
    for n in ("xl", "xo"):
        m = xgb.XGBClassifier()
        m.load_model(f"{WORK}/stage2_{n}.json")
        m.set_params(device="cuda")
        probs[n] = m.predict_proba(to_x(pool, STAGE2_FEATURES + ce_feats([n])))[:, 1]
        print(f"[{time.time() - T0:.0f}s] scored {n}", flush=True)
    base = pool.select(K + ["is_match", "is_val"])
    # Upper bound for any reranker: same matches per S1 as H at 0.75, but the
    # true candidates are taken first (oracle order within each S1's list).
    import os
    if os.environ.get("ORACLE"):
        sc = base.with_columns(pl.Series("prob", probs["xo"]))
        h = one_owner(sc.filter(pl.col("prob") >= 0.75))
        f_h = macro_f_beta(tv, h.filter("is_val"))
        n_per = h.group_by("source1_entity_id").len()
        cand = sc.join(n_per, on="source1_entity_id", how="inner").sort(
            ["source1_entity_id", "is_match", "prob"], descending=[False, True, True])
        orc = cand.with_columns(pl.int_range(pl.len()).over("source1_entity_id").alias("r")).filter(pl.col("r") < pl.col("len"))
        f_o = macro_f_beta(tv, orc.filter("is_val"))
        print(f"H at 0.75: {f_h:.5f}   oracle reranking (same counts): {f_o:.5f}   max reranker gain: {f_o - f_h:+.5f}", flush=True)
        # cardinality oracle: H's order, but the best prefix length per S1
        v = sc.filter("is_val").sort(["source1_entity_id", "prob"], descending=[False, True]).with_columns(
            pl.col("is_match").cum_sum().over("source1_entity_id").alias("tp"),
            (pl.int_range(pl.len()).over("source1_entity_id") + 1).alias("k"))
        v = v.join(tv.select("source1_entity_id", "true_count"), on="source1_entity_id")
        v = v.with_columns(pl.when(pl.col("tp") > 0).then(
            1.25 * (pl.col("tp") / pl.col("k")) * (pl.col("tp") / pl.col("true_count")) /
            (0.25 * pl.col("tp") / pl.col("k") + pl.col("tp") / pl.col("true_count"))).otherwise(0.0).alias("f"))
        best = v.group_by("source1_entity_id").agg(pl.col("f").max())
        full = tv.join(best, on="source1_entity_id", how="left").with_columns(
            pl.when(pl.col("true_count") == 0).then(1.0).otherwise(pl.col("f").fill_null(0.0)).alias("f"))
        print(f"cardinality oracle (H ranking, best count per S1): {full['f'].mean():.5f}", flush=True)
        hc = h.filter("is_val").group_by("source1_entity_id").len().rename({"len": "pred"})
        cm = tv.join(hc, on="source1_entity_id", how="left").with_columns(pl.col("pred").fill_null(0))
        cm = cm.with_columns(pl.col("true_count").clip(0, 6), pl.col("pred").clip(0, 6))
        print(cm.group_by(["true_count", "pred"]).len().pivot(on="pred", index="true_count", values="len").sort("true_count"), flush=True)
        return
    for w in (0.0, 0.3, 0.5, 0.7, 1.0):  # weight of the cross-fit model
        sc = base.with_columns(pl.Series("prob", w * probs["xo"] + (1 - w) * probs["xl"]))
        res = [(macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= t)).filter("is_val")), t)
               for t in (0.65, 0.70, 0.75, 0.80, 0.85)]
        best = max(res)
        print(f"w_xo={w:.1f}: best F0.5={best[0]:.5f} @t={best[1]:.2f} | " +
              " ".join(f"{t:.2f}:{f:.5f}" for f, t in res), flush=True)


if __name__ == "__main__":
    main()
