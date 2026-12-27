"""(1) Retrieval oracle for L: true pairs that never reached stage 2 are added
as correct predictions. (2) Exact expected-F0.5 selection (Poisson-binomial
over the entity's candidates) instead of the plug-in approximation.

  SIM_TAG=_d12 python exp_ef2.py
"""
import numpy as np
import polars as pl

from config import WORK
from exp_card import sim_scores
from exp_ef import ef_select
from train_model import macro_f_beta, one_owner

K = ["source1_entity_id", "entity_id"]
MAXC = 12  # candidates per entity considered in the exact expectation


def exact_select(lists, col, floor=0.02):
    d = lists.filter(pl.col(col) >= floor).sort(["source1_entity_id", col], descending=[False, True])
    d = d.with_columns(pl.int_range(pl.len()).over("source1_entity_id").alias("r")).filter(pl.col("r") < MAXC)
    g = d.group_by("source1_entity_id", maintain_order=True).agg(pl.col(col))
    keep_m = np.zeros(g.height, np.int32)
    for i, ps in enumerate(g[col].to_list()):
        p = np.asarray(ps, np.float64)
        n = len(p)
        best_m, best_v = 0, float(np.prod(1 - p))
        for m in range(1, n + 1):
            # TP ~ PoissonBinomial(p[:m]), rest R ~ PoissonBinomial(p[m:]); K = TP + R
            a = np.array([1.0])
            for q in p[:m]:
                a = np.convolve(a, [1 - q, q])
            b = np.array([1.0])
            for q in p[m:]:
                b = np.convolve(b, [1 - q, q])
            tp = np.arange(len(a))[:, None]
            rr = np.arange(len(b))[None, :]
            f = np.where(tp > 0, 1.25 * tp / (0.25 * (tp + rr) + m), 0.0)
            v = float((a[:, None] * b[None, :] * f).sum())
            if v > best_v:
                best_m, best_v = m, v
        keep_m[i] = best_m
    sel = g.select("source1_entity_id").with_columns(pl.Series("m_best", keep_m))
    return d.join(sel, on="source1_entity_id").filter(pl.col("r") < pl.col("m_best"))


def main():
    sc = sim_scores()
    truth = pl.read_parquet(f"{WORK}/truth_val.parquet")
    tv = truth.filter((truth["source1_entity_id"].hash(seed=99) % 10000) >= 1900)
    owned = one_owner(sc.filter(pl.col("prob") >= 0.02)).filter("is_val")
    L = ef_select(owned, "prob")
    f_l = macro_f_beta(tv, L)
    print(f"L (plug-in expected F0.5): {f_l:.5f}", flush=True)
    # retrieval oracle: pairs never retrieved are added as correct predictions
    in_pool = sc.filter("is_val").group_by("source1_entity_id").agg(pl.col("is_match").sum().alias("in_pool"))
    miss = tv.join(in_pool, on="source1_entity_id", how="left").with_columns(
        (pl.col("true_count") - pl.col("in_pool").fill_null(0)).clip(0, None).alias("miss"))
    print(f"true pairs never reaching stage 2: {miss['miss'].sum()} of {tv['true_count'].sum()}", flush=True)
    fake = miss.filter(pl.col("miss") > 0).select("source1_entity_id", pl.int_ranges(0, pl.col("miss")).alias("i")).explode("i")
    fake = fake.select("source1_entity_id", pl.format("MISS-{}-{}", "source1_entity_id", "i").alias("entity_id"),
                       pl.lit(1, pl.Int8).alias("is_match"))
    orc = pl.concat([L.select("source1_entity_id", "entity_id", pl.col("is_match").cast(pl.Int8)), fake])
    print(f"L + retrieval oracle: {macro_f_beta(tv, orc):.5f} ({macro_f_beta(tv, orc) - f_l:+.5f})", flush=True)
    ex = exact_select(owned, "prob")
    print(f"exact expected F0.5 selection: {macro_f_beta(tv, ex):.5f} ({macro_f_beta(tv, ex) - f_l:+.5f})", flush=True)


if __name__ == "__main__":
    main()
