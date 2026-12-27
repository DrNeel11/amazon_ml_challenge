"""Test scoring with the cross-encoder stage 2 (model from exp_ce.py).

  python predict_ce.py frames    # stage-2 feature frames per country -> <WORK>/test_s2_<c>.parquet
  python predict_ce.py missing   # CE-score frame pairs absent from ce_test.parquet
  python predict_ce.py pairs     # all frame pairs -> <WORK>/test_pairs_all.parquet (for score_test)
  python predict_ce.py predict   # join CE, add CE context, score -> <WORK>/test_scored_<CE_SET>.parquet
CE_SET=ce (default) or e.g. ce,xl picks the cross-encoder scores and the
matching stage-2 model saved by exp_ce.py.
"""
import os
import sys

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from train_model import S1_FOLD_PATHS, load_model, stage2_frame, to_x
from exp_ce import EXTRA, ce_context, ce_extra, ce_feats
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from tfidf_candidates import split_countries

COUNTRIES = split_countries("test")
NAMES = os.environ.get("CE_SET", "ce").split(",")
KEYS = ["source1_entity_id", "entity_id"]
# stage-1 cut applied before the final model: candidate_pairs.tsv is exactly
# the set scored here. 0.02 costs 1e-5 F0.5 on the test-like simulation and
# removes 10% of candidates (exp_pmin.py); 0.03 would drop twice as many true
# pairs that the XLM-R cross-encoder still recognizes.
P1_CUT = float(os.environ.get("PCE_P1CUT", "0.02"))


def frame_path(c):
    return f"{WORK}/test_s2_{c}.parquet"


def cmd_frames():
    models = [load_model(p) for p in S1_FOLD_PATHS]
    for c in os.environ.get("PCE_COUNTRIES", ",".join(COUNTRIES)).split(","):
        df = stage2_frame("test", c, None, models, oof=False)
        df.write_parquet(frame_path(c))
        print(c, df.height, flush=True)


def ce_all(n):
    parts = [pl.read_parquet(f"{WORK}/{n}_test.parquet")]
    if os.path.exists(f"{WORK}/{n}_test_extra.parquet"):
        parts.append(pl.read_parquet(f"{WORK}/{n}_test_extra.parquet"))
    return pl.concat(parts).unique(subset=KEYS).rename({"ce": n})


def cmd_pairs():
    pl.concat([pl.read_parquet(frame_path(c), columns=KEYS) for c in COUNTRIES]).write_parquet(f"{WORK}/test_pairs_all.parquet")


def cmd_missing():
    from cross_encoder import score, texts
    have = pl.read_parquet(f"{WORK}/ce_test.parquet")
    keys = ["source1_entity_id", "entity_id"]
    miss = pl.concat([pl.read_parquet(frame_path(c), columns=keys) for c in COUNTRIES]).join(have, on=keys, how="anti")
    old = f"{WORK}/ce_test_extra.parquet"
    if os.path.exists(old):
        miss = miss.join(pl.read_parquet(old, columns=keys), on=keys, how="anti")
    print("missing pairs", miss.height, flush=True)
    new = score(miss, texts(["test"]))
    if os.path.exists(old):
        new = pl.concat([pl.read_parquet(old), new])
    new.write_parquet(old)
    print("wrote ce_test_extra", flush=True)


def cmd_predict():
    m = xgb.XGBClassifier()
    m.load_model(os.environ.get("PCE_MODEL") or f"{WORK}/stage2_{'_'.join(NAMES)}{'_x' if EXTRA else ''}.json")
    ces = {n: ce_all(n) for n in NAMES}
    out = []
    for c in COUNTRIES:
        df = pl.read_parquet(frame_path(c)).filter(pl.col("p1") >= P1_CUT)
        df = rival_features(df.drop([c2 for c2 in RIVAL_COLS if c2 in df.columns]))
        for n in NAMES:
            df = df.join(ces[n], on=KEYS, how="left")
            print(c, "rows", df.height, f"missing {n}", df[n].null_count(), flush=True)
        df = df.with_columns(ce_context(NAMES))
        if EXTRA:
            df = df.with_columns(ce_extra(NAMES))
        prob = m.predict_proba(to_x(df, STAGE2_FEATURES + ce_feats(NAMES)))[:, 1].astype(np.float32)
        out.append(df.select(KEYS + ["p1"] + NAMES)
                     .with_columns(pl.Series("prob", prob), pl.lit(c).alias("country")))
    res = pl.concat(out)
    res.write_parquet(f"{WORK}/test_scored_{'_'.join(NAMES)}{os.environ.get('PCE_TAG', '')}.parquet")
    print("wrote test_scored_ce", res.height, flush=True)


if __name__ == "__main__":
    {"frames": cmd_frames, "missing": cmd_missing, "pairs": cmd_pairs, "predict": cmd_predict}[sys.argv[1]]()
