"""Train the two-stage classifier and tune the decision threshold.

Stages (run each as its own process — on this memory-constrained machine a
fresh process per stage avoids allocator fragmentation):

  fit1   Stage-1 pair classifier, trained twice on entity-level folds of the
         training entities (fold models are what give stage 2 honest
         out-of-fold scores). Rows: all positives + every "hard" negative
         (top 3 of its S1 list under any main cosine) + a 15% sample of the
         easy negatives.
  fit2   Stage-2 sibling-aware classifier (see stage2.py) on out-of-fold
         stage-1 scores of the training entities.
  tune   Scores the held-out entities' full candidate lists through both
         stages, applies the one-owner constraint (each S2/S3 record belongs
         to at most one S1 entity — exact on the train ground truth, so it is
         kept only for its highest-probability S1), and sweeps the threshold
         for macro-averaged per-entity F_0.5 exactly as the challenge scores
         it: entities with no surviving prediction count as empty
         predictions, true singletons score 1.0 only when left empty.

Split: Source-1 entities (not rows) are split 80/20 by a hash of the id.
Only the S1 entities sampled for train candidate generation
(tfidf_candidates.s1_rows) are in play.
"""
import json
import os
import sys

import numpy as np
import polars as pl
import xgboost as xgb

from features import FEATURE_COLS
from stage2 import P_MIN, STAGE2_FEATURES, add_stage2_features, source_texts
from tfidf_candidates import s1_rows

PP = "D:/ml_amazon_work/pp"
FEATS = "D:/ml_amazon_work/feats"
GT = "../../../dataset/train/train_ground_truth.tsv"
MODELS = "../../../models"
S1_FOLD_PATHS = [f"{MODELS}/stage1_fold{i}.json" for i in (0, 1)]
S2_PATH = f"{MODELS}/stage2.json"
THRESH_PATH = f"{MODELS}/threshold.json"
S2_TRAIN_CACHE = "D:/ml_amazon_work/stage2_train.parquet"
COUNTRIES = ["India", "US"]
VAL_FRAC = 0.2
EASY_NEG_RATE = 0.10
BETA2 = 0.25


def sampled_ids():
    ids = pl.concat([s1_rows("train", c).select("entity_id") for c in COUNTRIES]).collect()
    ids = ids.rename({"entity_id": "source1_entity_id"})
    is_val = (ids["source1_entity_id"].hash(seed=42) % 10000) < int(VAL_FRAC * 10000)
    train = ids.filter(~is_val).with_columns(
        (pl.col("source1_entity_id").hash(seed=77) % 2).cast(pl.Int8).alias("fold")
    )
    return train, ids.filter(is_val)


def feats_lf(split, country):
    return pl.concat([pl.scan_parquet(f"{FEATS}/{split}_{country}_{s}/*.parquet") for s in ("s2", "s3")])


def to_x(df, cols):
    return df.select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()


def new_model(n_estimators):
    # depth 10 / 2000 trees: on validation the old depth-8 / 500-tree stage 2
    # was clearly underfit (F0.5 0.9717 -> 0.9741 with this size; early
    # stopping on a held-out 5% never triggered before 2000 trees).
    return xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=10, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
        eval_metric="aucpr", tree_method="hist", n_jobs=-1, device="cuda",
    )


def load_model(path):
    m = xgb.XGBClassifier()
    m.load_model(path)
    return m


def cmd_fit1():
    train_ids, _ = sampled_ids()
    hard = pl.min_horizontal("rk_cos_all", "rk_cos_name", "rk_cos_addr") <= 3
    easy_keep = (pl.col("source1_entity_id") + pl.col("entity_id")).hash(seed=5) % 1000 < int(EASY_NEG_RATE * 1000)
    os.makedirs(MODELS, exist_ok=True)
    for fold in (0, 1):
        ids = train_ids.filter(pl.col("fold") == fold).select("source1_entity_id")
        tr = (
            pl.concat([feats_lf("train", c) for c in COUNTRIES])
            .join(ids.lazy(), on="source1_entity_id", how="semi")
            .filter((pl.col("is_match") == 1) | hard | easy_keep)
            .collect(engine="streaming")
        )
        y = tr["is_match"].to_numpy()
        X = to_x(tr, FEATURE_COLS)
        del tr
        print(f"fold {fold}: fit rows={len(y)} positives={int(y.sum())}", flush=True)
        m = new_model(1500)
        m.fit(X, y)
        m.save_model(S1_FOLD_PATHS[fold])
        del X, y
    imp = sorted(zip(FEATURE_COLS, m.feature_importances_), key=lambda t: -t[1])
    print("stage-1 top features:", ", ".join(f"{k}={v:.3f}" for k, v in imp[:10]), flush=True)


def stage1_reduced(split, country, ids_df, models, oof):
    """All candidate rows of `country` (restricted to ids_df entities if
    given), scored by stage 1, keeping rows with p1 >= P_MIN.

    oof=True: ids_df has a `fold` column and each row is scored by the model
    of the *other* fold. Otherwise the fold models are averaged.
    """
    lf = feats_lf(split, country)
    if ids_df is not None:
        lf = lf.join(ids_df.lazy(), on="source1_entity_id", how="semi" if not oof else "inner")
    keep_cols = ["source1_entity_id", "entity_id"] + FEATURE_COLS + (["is_match"] if split == "train" else [])
    parts = []
    for batch in lf.collect_batches(chunk_size=2_000_000):
        X = to_x(batch, FEATURE_COLS)
        if oof:
            fold = batch["fold"].to_numpy()
            p = np.where(fold == 0, models[1].predict_proba(X)[:, 1], models[0].predict_proba(X)[:, 1])
        else:
            p = (models[0].predict_proba(X)[:, 1] + models[1].predict_proba(X)[:, 1]) / 2
        parts.append(batch.select(keep_cols).with_columns(pl.Series("p1", p.astype(np.float32))).filter(pl.col("p1") >= P_MIN))
    return pl.concat(parts)


def stage2_frame(split, country, ids_df, models, oof):
    red = stage1_reduced(split, country, ids_df, models, oof)
    return add_stage2_features(
        red, source_texts(PP, split, country, ["s1"]), source_texts(PP, split, country, ["s2", "s3"])
    )


def cmd_fit2():
    train_ids, _ = sampled_ids()
    models = [load_model(p) for p in S1_FOLD_PATHS]
    frames = [stage2_frame("train", c, train_ids, models, oof=True) for c in COUNTRIES]
    df = pl.concat(frames)
    df.write_parquet(S2_TRAIN_CACHE)
    y = df["is_match"].to_numpy()
    X = to_x(df, STAGE2_FEATURES)
    print(f"stage-2 fit rows={len(y)} positives={int(y.sum())}", flush=True)
    del df
    m = new_model(2000)
    m.fit(X, y)
    m.save_model(S2_PATH)
    imp = sorted(zip(STAGE2_FEATURES, m.feature_importances_), key=lambda t: -t[1])
    print("stage-2 top features:", ", ".join(f"{k}={v:.3f}" for k, v in imp[:12]), flush=True)


def one_owner(pred, col="prob"):
    """Keep each S2/S3 record only for its highest-probability S1 entity."""
    return pred.sort(col, descending=True).unique(subset="entity_id", keep="first")


def macro_f_beta(entities, pred):
    agg = pred.group_by("source1_entity_id").agg(
        pl.len().alias("pred_count"), pl.col("is_match").sum().alias("tp")
    )
    full = entities.join(agg, on="source1_entity_id", how="left").with_columns(
        pl.col("pred_count").fill_null(0), pl.col("tp").fill_null(0)
    )
    p = full["pred_count"].to_numpy().astype(np.float64)
    tp = full["tp"].to_numpy().astype(np.float64)
    t = full["true_count"].to_numpy().astype(np.float64)
    scores = np.zeros(len(full))
    scores[(t == 0) & (p == 0)] = 1.0
    ok = (t > 0) & (p > 0) & (tp > 0)
    prec, rec = tp[ok] / p[ok], tp[ok] / t[ok]
    scores[ok] = (1 + BETA2) * prec * rec / (BETA2 * prec + rec)
    return float(scores.mean())


def score_both_stages(split, country, ids_df):
    """Stage-1 + stage-2 scores for a country; returns rows with p1 and prob."""
    s1_models = [load_model(p) for p in S1_FOLD_PATHS]
    s2_model = load_model(S2_PATH)
    df = stage2_frame(split, country, ids_df, s1_models, oof=False)
    prob = s2_model.predict_proba(to_x(df, STAGE2_FEATURES))[:, 1].astype(np.float32)
    keep = ["source1_entity_id", "entity_id", "p1"] + (["is_match"] if "is_match" in df.columns else [])
    return df.select(keep).with_columns(pl.Series("prob", prob))


S2_VAL_CACHE = "D:/ml_amazon_work/stage2_val.parquet"
TRUTH_VAL_CACHE = "D:/ml_amazon_work/truth_val.parquet"


def val_truth(val_ids):
    return (
        pl.scan_csv(GT, separator="\t", infer_schema_length=0)
        .join(val_ids.lazy(), on="source1_entity_id", how="semi")
        .select(
            "source1_entity_id",
            pl.col("matched_entity_ids").str.split(",").list.drop_nulls().list.len().fill_null(0).alias("true_count"),
        )
        .collect()
    )


def sweep(truth, scored, write=True):
    best = (0.5, -1.0)
    for t in np.round(np.arange(0.2, 0.96, 0.05), 3):
        f1 = macro_f_beta(truth, one_owner(scored.filter(pl.col("p1") >= t), "p1"))
        f2 = macro_f_beta(truth, one_owner(scored.filter(pl.col("prob") >= t)))
        print(f"  t={t:.2f} stage1 F0.5={f1:.4f}  stage2 F0.5={f2:.4f}", flush=True)
        if f2 > best[1]:
            best = (float(t), f2)
    print(f"best threshold={best[0]:.2f} val F0.5={best[1]:.4f}", flush=True)
    if write:
        with open(THRESH_PATH, "w") as fh:
            json.dump({"threshold": best[0], "one_owner": True, "val_f0.5": best[1]}, fh, indent=2)
    return best


def cmd_tune():
    """Full validation. Also caches the finished stage-2 validation frame and
    the truth counts so `quick` experiments skip all stage-1 work."""
    _, val_ids = sampled_ids()
    truth = val_truth(val_ids)
    truth.write_parquet(TRUTH_VAL_CACHE)
    s1_models = [load_model(p) for p in S1_FOLD_PATHS]
    frame = pl.concat([stage2_frame("train", c, val_ids, s1_models, oof=False) for c in COUNTRIES])
    frame.write_parquet(S2_VAL_CACHE)
    prob = load_model(S2_PATH).predict_proba(to_x(frame, STAGE2_FEATURES))[:, 1].astype(np.float32)
    scored = frame.select("source1_entity_id", "entity_id", "p1", "is_match").with_columns(pl.Series("prob", prob))
    del frame
    scored.write_parquet("D:/ml_amazon_work/val_scored.parquet")
    print(f"val entities={truth.height} scored rows={scored.height} "
          f"positives kept={int(scored['is_match'].sum())} of {int(truth['true_count'].sum())} true pairs", flush=True)
    sweep(truth, scored)


def cmd_quick():
    """Fast stage-2 experiment loop on the cached train/val stage-2 frames
    (written by fit2 and tune): refit stage 2 and sweep thresholds in a few
    minutes, without re-running stage 1. Does not overwrite saved models."""
    truth = pl.read_parquet(TRUTH_VAL_CACHE)
    tr = pl.read_parquet(S2_TRAIN_CACHE)
    y = tr["is_match"].to_numpy()
    X = to_x(tr, STAGE2_FEATURES)
    del tr
    m = new_model(500)
    m.fit(X, y)
    del X, y
    va = pl.read_parquet(S2_VAL_CACHE)
    prob = m.predict_proba(to_x(va, STAGE2_FEATURES))[:, 1].astype(np.float32)
    scored = va.select("source1_entity_id", "entity_id", "p1", "is_match").with_columns(pl.Series("prob", prob))
    sweep(truth, scored, write=False)


if __name__ == "__main__":
    {"fit1": cmd_fit1, "fit2": cmd_fit2, "tune": cmd_tune, "quick": cmd_quick}[sys.argv[1]]()
