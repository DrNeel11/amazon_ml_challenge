"""Record-level "is this a real corrupted copy?" text model.

About 27% of train Source-2/3 records (and ~41% of test ones) belong to no
Source-1 entity: decoys and other businesses. True copies went through the
generator's corruption step and carry its fingerprints (casing changes,
doubled spaces, inserted tags like "(ID: 17147)", "M/s", "[Center]",
"PMB 3419", native-script words, ...). A linear model on hashed character
1-4-grams of the raw "name | address" text separates owned from unowned
records with AUC ~0.85 — far more than the handful of style counts in
style.py (0.77) — and its score becomes the pair feature ``rec_copy``.

Leakage control: train records are scored out-of-fold (2 folds by record-id
hash), so a record's own label never informs its feature. Test records get
the average of both fold models.

France has no training labels, so transfer is checked on pseudo-labels: test
France records that v-previous matched with high confidence (owned) vs.
records no S1 claims at all (unowned). If the AUC there is poor, France
records get the train median instead of a misleading score.

Output: <WORK>/copy_scores.parquet (entity_id, rec_copy).
"""
import os
import sys
import time

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

from config import DATASET, GT, WORK

OUT = f"{WORK}/copy_scores.parquet"
N_FEATURES = 2 ** 21
FIT_ROWS = 1_200_000          # per fold model (bounds memory)
CHUNK = 400_000
FRANCE_MIN_AUC = 0.70

VEC = HashingVectorizer(analyzer="char", ngram_range=(1, 4), n_features=N_FEATURES, lowercase=False,
                        alternate_sign=False, norm="l2", dtype=np.float32)


def _text(df):
    return df.select(
        pl.concat_str([
            pl.col("entity_id").str.slice(0, 2), pl.col("country"),
            pl.col("business_name").fill_null("<N>"), pl.col("business_address").fill_null("<NONE>"),
        ], separator=" | ")
    ).to_series().to_list()


def _records(split):
    return pl.concat([
        pl.read_csv(f"{DATASET}/{split}/{split}_source{s}.tsv", separator="\t", infer_schema_length=0, quote_char=None)
        for s in (2, 3)
    ])


def _score(models, df):
    out = np.empty((df.height, len(models)), dtype=np.float32)
    for s in range(0, df.height, CHUNK):
        X = VEC.transform(_text(df.slice(s, CHUNK)))
        for j, m in enumerate(models):
            out[s:s + CHUNK, j] = m.decision_function(X)
    return out


def main(france_pseudo=None):
    t0 = time.time()
    owned = (
        pl.read_csv(GT, separator="\t", infer_schema_length=0)
        .select(pl.col("matched_entity_ids").str.split(",").alias("entity_id")).explode("entity_id")
        .drop_nulls().unique().with_columns(pl.lit(1, dtype=pl.Int8).alias("y"))
    )
    tr = _records("train").join(owned, on="entity_id", how="left").with_columns(pl.col("y").fill_null(0))
    fold = (tr["entity_id"].hash(seed=31) % 2).to_numpy()
    models = []
    for f in (0, 1):
        fit = tr.filter(pl.Series(fold == f)).sample(min(FIT_ROWS, int((fold == f).sum())), seed=f)
        m = SGDClassifier(loss="log_loss", alpha=2e-7, max_iter=8, tol=None, random_state=f)
        m.fit(VEC.transform(_text(fit)), fit["y"].to_numpy())
        models.append(m)
        print(f"fold {f} model fit on {fit.height} records ({time.time() - t0:.0f}s)", flush=True)

    s = _score(models, tr)
    oof = np.where(fold == 0, s[:, 1], s[:, 0])      # the model that did NOT see the record
    print(f"train OOF AUC={roc_auc_score(tr['y'].to_numpy(), oof):.4f} ({time.time() - t0:.0f}s)", flush=True)
    parts = [pl.DataFrame({"entity_id": tr["entity_id"], "rec_copy": oof})]
    median = float(np.median(oof))
    del tr

    te = _records("test")
    st = _score(models, te).mean(axis=1)
    rec = te.select("entity_id", "country").with_columns(pl.Series("rec_copy", st))
    if france_pseudo is not None and os.path.exists(france_pseudo):
        ps = pl.read_parquet(france_pseudo).join(rec, on="entity_id")
        auc = roc_auc_score(ps["y"].to_numpy(), ps["rec_copy"].to_numpy())
        print(f"France pseudo-label AUC={auc:.4f} on {ps.height} records", flush=True)
        if auc < FRANCE_MIN_AUC:
            rec = rec.with_columns(
                pl.when(pl.col("country") == "France").then(pl.lit(median, dtype=pl.Float32))
                .otherwise(pl.col("rec_copy")).alias("rec_copy")
            )
            print("France scores replaced by the train median (transfer too weak)", flush=True)
    parts.append(rec.select("entity_id", "rec_copy"))
    out = pl.concat(parts).with_columns(pl.col("rec_copy").cast(pl.Float32))
    out.write_parquet(OUT)
    print(f"wrote {OUT}: {out.height} records ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
