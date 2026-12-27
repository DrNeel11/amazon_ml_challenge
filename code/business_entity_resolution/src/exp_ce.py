"""A/B: stage 2 with vs without the cross-encoder score, on the test-like
India/US simulation (rivals + one-owner over all train+val S1 entities, 19%
of owners dropped). Both models are trained on the same CE_FOLD-1 train
entities, for which the cross-encoder score is out-of-sample."""
import os
import time

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from cross_encoder import ce_fold
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import macro_f_beta, one_owner, to_x

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def ce_context(names):
    out = []
    for n in names:
        out += [pl.col(n).rank("min", descending=True).over("entity_id").cast(pl.Float32).alias(f"{n}_rank_claim"),
                (pl.col(n).max().over("entity_id") - pl.col(n)).cast(pl.Float32).alias(f"{n}_gap_claim"),
                pl.col(n).rank("min", descending=True).over("source1_entity_id").cast(pl.Float32).alias(f"{n}_rank_list")]
    return out


EXTRA = os.environ.get("CE_EXTRA") == "1"


def ce_extra(names):
    """List-normalized scores (softmax over the S1 entity's candidates, the
    list entropy, gap to the list's best) and, for two models, their
    disagreement."""
    out = []
    for n in names:
        e = (pl.col(n) - pl.col(n).max().over("source1_entity_id")).exp()
        sm = e / e.sum().over("source1_entity_id")
        out += [sm.cast(pl.Float32).alias(f"{n}_sm"),
                (-(sm * (sm + 1e-9).log()).sum().over("source1_entity_id")).cast(pl.Float32).alias(f"{n}_ent"),
                (pl.col(n).max().over("source1_entity_id") - pl.col(n)).cast(pl.Float32).alias(f"{n}_gap_list")]
    if len(names) == 2:
        a, b = names
        out += [(pl.col(a) - pl.col(b)).cast(pl.Float32).alias("ce_diff"),
                ((pl.col(a) > 0) != (pl.col(b) > 0)).cast(pl.Float32).alias("ce_disagree")]
    return out


def ce_extra_feats(names):
    return [f for n in names for f in (f"{n}_sm", f"{n}_ent", f"{n}_gap_list")] + (["ce_diff", "ce_disagree"] if len(names) == 2 else [])


def ce_feats(names):
    base = [f for n in names for f in (n, f"{n}_rank_claim", f"{n}_gap_claim", f"{n}_rank_list")]
    return base + (ce_extra_feats(names) if EXTRA else [])


def model():
    return xgb.XGBClassifier(n_estimators=int(os.environ.get("ER_TREES", "2000")),
                             max_depth=int(os.environ.get("ER_DEPTH", "10")),
                             learning_rate=float(os.environ.get("ER_LR", "0.05")), subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                             eval_metric="aucpr", tree_method="hist", device=os.environ.get("ER_DEVICE", "cuda"),
                             n_jobs=int(os.environ.get("ER_THREADS", "0")) or None)


def main():
    cols = ["source1_entity_id", "entity_id", "is_match"] + [c for c in STAGE2_FEATURES if c not in RIVAL_COLS]
    pool = pl.concat([
        pl.read_parquet(f"{WORK}/stage2_train.parquet", columns=cols).with_columns(pl.lit(False).alias("is_val")),
        pl.read_parquet(f"{WORK}/stage2_val.parquet", columns=cols).with_columns(pl.lit(True).alias("is_val")),
    ])
    names = os.environ.get("CE_SET", "ce").split(",")
    for n in names:  # e.g. "ce" (MiniLM) and "xl" (XLM-R); column = model name
        pool = pool.join(pl.read_parquet(f"{WORK}/{n}_pool.parquet").rename({"ce": n}) if n != "ce" else
                         pl.read_parquet(f"{WORK}/ce_pool.parquet"), on=["source1_entity_id", "entity_id"], how="left")
    keep = (pool["source1_entity_id"].hash(seed=99) % 10000) >= 1900
    pool = rival_features(pool.filter(keep))
    # record-side CE context: this S1's CE vs the best other claimant of the record
    pool = pool.with_columns(ce_context(names))
    if EXTRA:
        pool = pool.with_columns(ce_extra(names))
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    is_val = pool["is_val"].to_numpy()
    trn = (~is_val) & (ce_fold(pool["source1_entity_id"]) == 1)
    y = pool["is_match"].to_numpy()
    log(f"pool {pool.height} rows; stage-2 training rows (CE fold 1) {trn.sum()}")
    va = pool.filter("is_val")
    from sklearn.metrics import roc_auc_score
    for n in names:
        log(f"{n} alone AUC on val pairs: {roc_auc_score(va['is_match'].to_numpy(), va[n].to_numpy()):.5f}")

    runs = [("without CE", [])] if len(names) == 1 else []
    runs += [(f"with {n}", [n]) for n in names] + ([(f"with {'+'.join(names)}", names)] if len(names) > 1 else [])
    only = os.environ.get("AB_ONLY")  # e.g. "xl" or "ce+xl": run just that variant
    if only:
        runs = [r for r in runs if r[0] == f"with {only}"]
    for tag, ns in runs:
        feats = STAGE2_FEATURES + ce_feats(ns)
        X = to_x(pool, feats)
        m = model().fit(X[trn], y[trn])
        p = m.predict_proba(X)[:, 1]
        sc = pool.select("source1_entity_id", "entity_id", "is_match", "is_val").with_columns(pl.Series("prob", p))
        res = []
        for t in np.round(np.arange(0.50, 0.91, 0.05), 3):
            res.append((macro_f_beta(tv, one_owner(sc.filter(pl.col("prob") >= t)).filter("is_val")), t))
        best = max(res)
        log(f"{tag}: best F0.5={best[0]:.5f} @t={best[1]:.2f} | " + " ".join(f"{t:.2f}:{f:.5f}" for f, t in res))
        if ns:
            m.save_model(f"{WORK}/stage2_{'_'.join(ns)}{'_x' if EXTRA else ''}.json")
            imp = sorted(zip(feats, m.feature_importances_), key=lambda t: -t[1])[:10]
            log("top:", ", ".join(f"{k}={v:.3f}" for k, v in imp))
    log("DONE")


if __name__ == "__main__":
    main()
