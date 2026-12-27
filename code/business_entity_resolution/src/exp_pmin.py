"""Stage-1 cut before the final model (candidate_pairs.tsv = what stage 2
scores): F0.5 on the test-like simulation and candidates per S1 for several
p1 cut-offs. Rival/sibling-derived CE context is recomputed on the cut set,
exactly as inference would see it."""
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
    base = pl.concat([
        pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val")),
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val")),
    ]).join(pl.read_parquet(f"{WORK}/ce_pool.parquet"), on=["source1_entity_id", "entity_id"], how="left")
    base = base.filter((base["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    m = xgb.XGBClassifier()
    m.load_model(f"{WORK}/stage2_ce.json")
    m.set_params(device="cpu")
    test = pl.read_parquet(f"{WORK}/test_scored_ce_v10.parquet", columns=["source1_entity_id", "p1"])
    n_test = 1_732_544
    for cut in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        pool = rival_features(base.filter(pl.col("p1") >= cut)).with_columns(ce_context(["ce"]))
        p = m.predict_proba(to_x(pool, STAGE2_FEATURES + ce_feats(["ce"])))[:, 1]
        sc = pool.select("source1_entity_id", "entity_id", "is_match", "is_val").with_columns(pl.Series("prob", p))
        f = max(macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= t)).filter("is_val")) for t in (0.70, 0.75, 0.80))
        print(f"[{time.time() - T0:.0f}s] p1>={cut:.2f}: F0.5={f:.5f}  test candidates/S1={test.filter(pl.col('p1') >= cut).height / n_test:.2f}", flush=True)


if __name__ == "__main__":
    main()
