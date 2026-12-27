"""Cross-fitted XLM-R cross-encoder ("xo"): stage 2 on ALL train entities.

Model xl was fine-tuned on CE fold 0 entities, model xl1 on CE fold 1. Every
train row gets an out-of-sample score from the model that did NOT see its
entity (fold 1 rows <- xl, fold 0 rows <- xl1); validation and test rows get
the average of both. Stage 2 can then train on all train entities instead of
half. Evaluated on the test-like simulation against the single-model,
half-data baseline (with xl: 0.98945).

  python exp_xfit.py eval    # A/B + saves <WORK>/stage2_xo.json
  python exp_xfit.py test    # <WORK>/xo_test.parquet = mean of xl_test and xl1_test
"""
import os
import sys
import time

import numpy as np
import polars as pl

from config import WORK
from cross_encoder import ce_fold
from exp_ce import EXTRA, ce_context, ce_extra, ce_feats, model
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import macro_f_beta, one_owner, to_x

T0 = time.time()
K = ["source1_entity_id", "entity_id"]


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def cmd_eval():
    cols = K + ["is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    pool = pl.concat([
        pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val")),
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val")),
    ])
    pool = (pool.join(pl.read_parquet(f"{WORK}/xl_pool.parquet").rename({"ce": "xl"}), on=K, how="left")
                .join(pl.read_parquet(f"{WORK}/xl1_pool.parquet").rename({"ce": "xl1"}), on=K, how="left"))
    fold = pl.Series("f", ce_fold(pool["source1_entity_id"]))
    pool = pool.with_columns(fold).with_columns(
        pl.when(pl.col("is_val")).then((pl.col("xl") + pl.col("xl1")) / 2)
          .when(pl.col("f") == 1).then(pl.col("xl"))
          .otherwise(pl.col("xl1")).cast(pl.Float32).alias("xo"))
    log("missing xo:", pool["xo"].null_count())
    pool = rival_features(pool.filter((pool["source1_entity_id"].hash(seed=99) % 10000) >= 1900))
    pool = pool.with_columns(ce_context(["xo"]))
    if EXTRA:
        pool = pool.with_columns(ce_extra(["xo"]))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    is_val = pool["is_val"].to_numpy()
    y = pool["is_match"].to_numpy()
    f1 = pool["f"].to_numpy() == 1
    feats = STAGE2_FEATURES + ce_feats(["xo"])
    X = to_x(pool, feats)
    runs = {"half data (fold 1), averaged val score": (~is_val) & f1, "ALL train entities": ~is_val}
    only = os.environ.get("XF_ONLY")
    for tag, trn in runs.items():
        if only and only not in tag:
            continue
        log(f"{tag}: training rows {trn.sum()}")
        m = model().fit(X[trn], y[trn])
        p = m.predict_proba(X)[:, 1]
        sc = pool.select(K + ["is_match", "is_val"]).with_columns(pl.Series("prob", p))
        res = [(macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= t)).filter("is_val")), t)
               for t in np.round(np.arange(0.50, 0.91, 0.05), 3)]
        best = max(res)
        log(f"{tag}: best F0.5={best[0]:.5f} @t={best[1]:.2f} | " + " ".join(f"{t:.2f}:{f:.5f}" for f, t in res))
        if tag.startswith("ALL"):
            m.save_model(f"{WORK}/stage2_xo{'_x' if EXTRA else ''}{os.environ.get('XF_TAG', '')}.json")
            imp = sorted(zip(feats, m.feature_importances_), key=lambda t: -t[1])[:10]
            log("top:", ", ".join(f"{k}={v:.3f}" for k, v in imp))
    log("DONE")


def cmd_test():
    a = pl.read_parquet(f"{WORK}/xl_test.parquet")
    b = pl.read_parquet(f"{WORK}/xl1_test.parquet").rename({"ce": "ce1"})
    d = a.join(b, on=K, how="inner").with_columns(((pl.col("ce") + pl.col("ce1")) / 2).cast(pl.Float32).alias("ce")).drop("ce1")
    log("xo test pairs", d.height, "of", a.height)
    d.write_parquet(f"{WORK}/xo_test.parquet")


if __name__ == "__main__":
    {"eval": cmd_eval, "test": cmd_test}[sys.argv[1]]()
