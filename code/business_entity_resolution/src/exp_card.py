"""Adaptive cardinality on top of the final stage 2 (H, stage2_xo.json).

H keeps pairs with prob >= 0.75 (after one-owner). The oracle showed the
remaining India/US error is mostly a missing LAST copy, sitting just under the
threshold. Rule: after H's matches, keep extending the entity's list with the
next candidate while it is >= FLOOR and within GAP of the previous accepted
score. Parameters are tuned on one half of the validation entities and
reported on the other half.

  python exp_card.py   # caches <WORK>/sim_xo.parquet on first run
"""
import os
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
CACHE = f"{WORK}/sim_xo{os.environ.get('SIM_TAG', '')}.parquet"


def sim_scores():
    if os.path.exists(CACHE):
        return pl.read_parquet(CACHE)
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
    pool = pool.with_columns(ce_context(["xo"]))
    m = xgb.XGBClassifier()
    m.load_model(f"{WORK}/stage2_xo{os.environ.get('SIM_TAG', '')}.json")
    m.set_params(device="cuda")
    p = m.predict_proba(to_x(pool, STAGE2_FEATURES + ce_feats(["xo"])))[:, 1]
    out = pool.select(K + ["is_match", "is_val"]).with_columns(pl.Series("prob", p.astype(np.float32)))
    out.write_parquet(CACHE)
    return out


def extend(lists, floor, gap, thr=0.75):
    """lists: val rows after one-owner, sorted by (S1, prob desc), with rank r."""
    keep = lists.filter(pl.col("prob") >= thr)
    rest = lists.filter((pl.col("prob") < thr) & (pl.col("prob") >= floor))
    if gap <= 0 or rest.height == 0:
        return keep
    # iterative extension, up to 3 extra copies
    last = keep.group_by("source1_entity_id").agg(pl.col("prob").min().alias("last"), pl.col("r").max().alias("rlast"))
    added = []
    for _ in range(3):
        nxt = rest.join(last, on="source1_entity_id").filter(pl.col("r") == pl.col("rlast") + 1)
        nxt = nxt.filter(pl.col("last") - pl.col("prob") <= gap)
        if nxt.height == 0:
            break
        added.append(nxt.select(keep.columns))
        last = nxt.select("source1_entity_id", pl.col("prob").alias("last"), pl.col("r").alias("rlast"))
    return pl.concat([keep] + added) if added else keep


def main():
    sc = sim_scores()
    print(f"[{time.time() - T0:.0f}s] sim scores {sc.height}", flush=True)
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    owned = one_owner(sc.filter(pl.col("prob") >= 0.2)).filter("is_val")
    lists = owned.sort(["source1_entity_id", "prob"], descending=[False, True]).with_columns(
        pl.int_range(pl.len()).over("source1_entity_id").alias("r"))
    half = (pl.col("source1_entity_id").hash(seed=5) % 2)
    tune_ids, test_ids = tv.filter(half == 0), tv.filter(half == 1)

    def score(pred, ids):
        return macro_f_beta(ids, pred.join(ids.select("source1_entity_id"), on="source1_entity_id", how="semi"))

    base = extend(lists, 1.0, 0.0)
    print(f"H (0.75): tune half {score(base, tune_ids):.5f}  test half {score(base, test_ids):.5f}", flush=True)
    res = []
    for floor in (0.30, 0.40, 0.50, 0.60):
        for gap in (0.05, 0.10, 0.20, 0.30):
            pred = extend(lists, floor, gap)
            res.append((score(pred, tune_ids), floor, gap, pred))
    res.sort(key=lambda t: -t[0])
    for f_t, floor, gap, pred in res[:5]:
        print(f"floor={floor:.2f} gap={gap:.2f}: tune {f_t:.5f}  test {score(pred, test_ids):.5f}  "
              f"matches/S1 {pred.height / lists['source1_entity_id'].n_unique():.3f}", flush=True)


if __name__ == "__main__":
    main()
