"""Source-conditioned stage-2 experts vs the shared final stage 2 (H).

Same features and cross-fitted XLM-R score "xo" as exp_xfit.py; one expert
trained on S2 pairs, one on S3 pairs (all train entities), blended with H's
shared model at several weights, on the test-like simulation.
"""
import time

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from cross_encoder import ce_fold
from exp_ce import ce_context, ce_feats, model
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
    pool = pool.with_columns(ce_context(["xo"]))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    feats = STAGE2_FEATURES + ce_feats(["xo"])
    X = to_x(pool, feats)
    y = pool["is_match"].to_numpy()
    is_val = pool["is_val"].to_numpy()
    s3 = pool["entity_id"].str.starts_with("S3").to_numpy()
    h = xgb.XGBClassifier()
    h.load_model(f"{WORK}/stage2_xo.json")
    p_h = h.predict_proba(X)[:, 1]
    p_e = np.zeros_like(p_h)
    for src in (False, True):
        trn = (~is_val) & (s3 == src)
        m = model().fit(X[trn], y[trn])
        sel = s3 == src
        p_e[sel] = m.predict_proba(X[sel])[:, 1]
        print(f"[{time.time() - T0:.0f}s] expert {'S3' if src else 'S2'} trained on {trn.sum()} rows", flush=True)
    base = pool.select(K + ["is_match", "is_val"])
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        sc = base.with_columns(pl.Series("prob", a * p_e + (1 - a) * p_h))
        res = [(macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= t)).filter("is_val")), t) for t in (0.65, 0.70, 0.75, 0.80, 0.85)]
        best = max(res)
        print(f"expert weight {a:.2f}: best F0.5={best[0]:.5f} @t={best[1]:.2f} | " +
              " ".join(f"{t:.2f}:{f:.5f}" for f, t in res), flush=True)


if __name__ == "__main__":
    main()
