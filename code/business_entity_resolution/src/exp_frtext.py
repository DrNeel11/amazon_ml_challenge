"""France re-scoring with region/departement stripped from the raw text the
cross-encoders read (CE_FR_STRIP=1 in cross_encoder.py). India/US are left
exactly as in H.

  python exp_frtext.py pairs    # France test pairs above the stage-1 cut -> test_pairs_fr.parquet
  python exp_frtext.py predict  # needs xl_test_frs / xl1_test_frs -> test_scored_J.parquet
"""
import sys

import numpy as np
import polars as pl
import xgboost as xgb

from config import WORK
from exp_ce import ce_context, ce_feats
from predict_ce import P1_CUT
from stage2 import RIVAL_COLS, STAGE2_FEATURES, rival_features
from train_model import to_x

K = ["source1_entity_id", "entity_id"]


def frame():
    df = pl.read_parquet(f"{WORK}/test_s2_France.parquet").filter(pl.col("p1") >= P1_CUT)
    return rival_features(df.drop([c for c in RIVAL_COLS if c in df.columns]))


def cmd_pairs():
    frame().select(K).write_parquet(f"{WORK}/test_pairs_fr.parquet")


def cmd_predict():
    a = pl.read_parquet(f"{WORK}/xl_test_frs.parquet")
    b = pl.read_parquet(f"{WORK}/xl1_test_frs.parquet").rename({"ce": "ce1"})
    xo = a.join(b, on=K).select(K + [((pl.col("ce") + pl.col("ce1")) / 2).cast(pl.Float32).alias("xo")])
    df = frame().join(xo, on=K, how="left")
    print("France rows", df.height, "missing xo", df["xo"].null_count(), flush=True)
    df = df.with_columns(ce_context(["xo"]))
    m = xgb.XGBClassifier()
    m.load_model(f"{WORK}/stage2_xo.json")
    prob = m.predict_proba(to_x(df, STAGE2_FEATURES + ce_feats(["xo"])))[:, 1].astype(np.float32)
    fr = df.select(K + ["p1", "xo"]).with_columns(pl.Series("prob", prob), pl.lit("France").alias("country"))
    h = pl.read_parquet(f"{WORK}/test_scored_xo_final5.parquet")
    out = pl.concat([h.filter(pl.col("country") != "France"), fr.select(h.columns)])
    out.write_parquet(f"{WORK}/test_scored_J.parquet")
    print("wrote test_scored_J", out.height, flush=True)


if __name__ == "__main__":
    {"pairs": cmd_pairs, "predict": cmd_predict}[sys.argv[1]]()
