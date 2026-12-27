"""Does self-training (pseudo-labels) help an unlabeled country?

France has no labels. Proxy: pretend US is unlabeled. Train stage 2 (with
the cross-encoder features) on India only, pseudo-label the US train rows
with it (confident rows only, true labels ignored), retrain on India + US
pseudo-labels, and score US validation entities in the test-like simulation.
If pseudo-labels beat India-only on US, the same recipe is applied to France.
"""
import os
import time

import numpy as np
import polars as pl

from config import PP, WORK
from cross_encoder import ce_fold
from exp_ce import ce_context, ce_feats, model
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import macro_f_beta, one_owner, to_x

T0 = time.time()
GRID = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.97, 0.98]
SRC, TGT = os.environ.get("PS_SRC", "India"), os.environ.get("PS_TGT", "US")
HI, LO = float(os.environ.get("PS_HI", "0.95")), float(os.environ.get("PS_LO", "0.05"))


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def main():
    cols = ["source1_entity_id", "entity_id", "is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    pool = pl.concat([
        pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val")),
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val")),
    ]).join(pl.read_parquet(f"{WORK}/ce_pool.parquet"), on=["source1_entity_id", "entity_id"], how="left")
    ctry = pl.scan_parquet(f"{PP}/train_s1/*.parquet").select(
        pl.col("entity_id").alias("source1_entity_id"), "country").collect()
    pool = pool.join(ctry, on="source1_entity_id", how="left")
    keep = (pool["source1_entity_id"].hash(seed=99) % 10000) >= 1900
    pool = rival_features(pool.filter(keep)).with_columns(ce_context(["ce"]))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet").join(ctry, on="source1_entity_id", how="left")
    tv = truth.filter(((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900) & (pl.col("country") == TGT))

    feats = STAGE2_FEATURES + ce_feats(["ce"])
    X = to_x(pool, feats)
    y = pool["is_match"].to_numpy()
    is_val = pool["is_val"].to_numpy()
    india = (pool["country"] == SRC).to_numpy()
    us = (pool["country"] == TGT).to_numpy()
    f1 = ce_fold(pool["source1_entity_id"]) == 1
    src = (~is_val) & india & f1           # labelled source domain
    tgt = (~is_val) & us                   # "unlabelled" target rows
    log(f"rows {pool.height}; India train {src.sum()}; US unlabelled {tgt.sum()}; US val entities {tv.height}")

    def evaluate(p, tag):
        sc = pool.select("source1_entity_id", "entity_id", "is_match", "is_val", "country").with_columns(pl.Series("prob", p))
        res = [(macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= t)).filter(pl.col("is_val") & (pl.col("country") == TGT))), t)
               for t in GRID]
        best = max(res)
        log(f"{tag} [{SRC}->{TGT}]: F0.5={best[0]:.5f} @t={best[1]:.2f} | " + " ".join(f"{t:.2f}:{f:.5f}" for f, t in res))

    m = model().fit(X[src], y[src])
    p0 = m.predict_proba(X)[:, 1]
    evaluate(p0, "A India only")
    if os.environ.get("PS_ONLY_A"):
        return

    for rnd in (1, 2):
        conf = tgt & ((p0 >= HI) | (p0 <= LO))
        yp = (p0 >= HI).astype(int)
        acc = (yp[conf] == y[conf]).mean()
        log(f"round {rnd}: pseudo rows {conf.sum()} ({conf.sum() / tgt.sum():.1%} of US), label accuracy {acc:.4f}")
        Xt = np.concatenate([X[src], X[conf]])
        yt = np.concatenate([y[src], yp[conf]])
        p0 = model().fit(Xt, yt).predict_proba(X)[:, 1]
        evaluate(p0, f"B{rnd} India + US pseudo-labels")

    tr_us = tgt & f1
    orc = model().fit(np.concatenate([X[src], X[tr_us]]), np.concatenate([y[src], y[tr_us]])).predict_proba(X)[:, 1]
    evaluate(orc, "C oracle: India + US true labels")
    log("DONE")


if __name__ == "__main__":
    main()
