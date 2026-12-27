"""Per-source thresholds (S2 vs S3) for the final stage 2 (stage2_ce.json),
on the same test-like India/US simulation as exp_ce.py."""
import itertools
import time

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from exp_ce import ce_context, ce_feats
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import macro_f_beta, one_owner, to_x

T0 = time.time()


def main():
    cols = ["source1_entity_id", "entity_id", "is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    pool = pl.concat([
        pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val")),
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val")),
    ]).join(pl.read_parquet(f"{WORK}/ce_pool.parquet"), on=["source1_entity_id", "entity_id"], how="left")
    pool = rival_features(pool.filter((pool["source1_entity_id"].hash(seed=99) % 10000) >= 1900)).with_columns(ce_context(["ce"]))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    m = xgb.XGBClassifier()
    m.load_model(f"{WORK}/stage2_ce.json")
    m.set_params(device="cpu")
    p = m.predict_proba(to_x(pool, STAGE2_FEATURES + ce_feats(["ce"])))[:, 1]
    sc = pool.select("source1_entity_id", "entity_id", "is_match", "is_val").with_columns(
        pl.Series("prob", p), pl.col("entity_id").str.starts_with("S3").alias("s3"))
    print(f"[{time.time() - T0:.0f}s] scored", flush=True)
    grid = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    res = []
    for t2, t3 in itertools.product(grid, grid):
        thr = pl.when(pl.col("s3")).then(t3).otherwise(t2)
        f = macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= thr)).filter("is_val"))
        res.append((f, t2, t3))
    res.sort(reverse=True)
    base = [r for r in res if r[1] == r[2] == 0.75][0]
    print(f"single 0.75: {base[0]:.5f}", flush=True)
    for f, t2, t3 in res[:6]:
        print(f"S2>={t2:.2f} S3>={t3:.2f}: {f:.5f}", flush=True)


if __name__ == "__main__":
    main()
