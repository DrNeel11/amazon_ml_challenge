"""Expected-F0.5 selection per S1 on top of H's stage-2 probabilities.

For each S1 entity, candidates (after one-owner) are sorted by probability;
taking the top m gives expected tp = sum of their p and expected true count
T = sum of all the entity's p, so E[F0.5](m) ~ 1.25 * tp_m / (0.25 * T + m).
m = 0 is worth P(no match) = prod(1 - p). The m with the largest expectation
is kept. Variant "cal": probabilities isotonic-calibrated on the other half
of the validation entities first.

  python exp_ef.py
"""
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from config import WORK
from exp_card import sim_scores
from train_model import macro_f_beta, one_owner

K = ["source1_entity_id", "entity_id"]


def ef_select(lists, col, floor=0.02):
    d = lists.filter(pl.col(col) >= floor).sort(["source1_entity_id", col], descending=[False, True])
    d = d.with_columns(
        pl.col(col).cum_sum().over("source1_entity_id").alias("tp"),
        (pl.int_range(pl.len()).over("source1_entity_id") + 1).alias("m"),
        pl.col(col).sum().over("source1_entity_id").alias("T"),
        (1 - pl.col(col)).log().sum().over("source1_entity_id").exp().alias("p0"))
    d = d.with_columns((1.25 * pl.col("tp") / (0.25 * pl.col("T") + pl.col("m"))).alias("ef"))
    best = d.group_by("source1_entity_id").agg(
        pl.col("m").get(pl.col("ef").arg_max()).alias("m_best"), pl.col("ef").max().alias("ef_best"),
        pl.col("p0").first())
    best = best.with_columns(pl.when(pl.col("p0") > pl.col("ef_best")).then(0).otherwise(pl.col("m_best")).alias("m_best"))
    return d.join(best.select("source1_entity_id", "m_best"), on="source1_entity_id").filter(pl.col("m") <= pl.col("m_best"))


def main():
    sc = sim_scores()
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    owned = one_owner(sc.filter(pl.col("prob") >= 0.02)).filter("is_val")
    h = owned.filter(pl.col("prob") >= 0.75)
    halves = [tv.filter((pl.col("source1_entity_id").hash(seed=5) % 2) == f) for f in (0, 1)]

    def rep(tag, pred):
        per = [macro_f_beta(ids, pred.join(ids.select("source1_entity_id"), on="source1_entity_id", how="semi")) for ids in halves]
        print(f"{tag:28s} F0.5 {macro_f_beta(tv, pred):.5f}  halves {per[0]:.5f} {per[1]:.5f}  matches {pred.height}", flush=True)

    rep("H (threshold 0.75)", h)
    rep("expected-F0.5, raw p", ef_select(owned, "prob"))
    # isotonic calibration fitted on the other half
    owned = owned.with_columns((pl.col("source1_entity_id").hash(seed=5) % 2).alias("half"))
    cal = np.zeros(owned.height, np.float32)
    for f in (0, 1):
        tr = (owned["half"] != f).to_numpy()
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(owned["prob"].to_numpy()[tr], owned["is_match"].to_numpy()[tr])
        te = ~tr
        cal[te] = iso.predict(owned["prob"].to_numpy()[te])
    owned = owned.with_columns(pl.Series("pcal", cal))
    rep("expected-F0.5, calibrated p", ef_select(owned, "pcal"))


if __name__ == "__main__":
    main()
