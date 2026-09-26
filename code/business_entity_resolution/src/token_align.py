"""Word-alignment features: typo vs. replaced word.

The generator corrupts true copies with *typos* ("Nexance" -> "Neksance",
"Private" -> "Ptrivae") and dropped words, but it also plants *decoys*: a
different business at the same address whose name has one word swapped
("Martin Institute of Technology" -> "Murray Institute of Technology",
"ZA Chem" -> "ZB Chem", "Ember Seafood" -> "Koronyx Seafood"). Whole-string
similarities score both ~80 and cannot tell them apart.

Aligning words fixes that: for every word on one side take its best fuzzy
match on the other side. A typo leaves every word with a close partner; a
swapped word leaves an unmatched word on *both* sides; a dropped word leaves
one side unmatched only. Computed in both directions for the core name
(noise words removed) and for the street-level address words.

Fully vectorised: rows are exploded to (row, word_a) x (row, word_b) pairs
and scored with rapidfuzz's multi-threaded cpdist — no Python per-row loop.
"""
import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

MISS = 70.0        # best-partner similarity below this = word has no partner
MAX_WORDS = 8      # cap per side (bounds the per-row cross product)


def _words(s):
    return s.list.eval(pl.element().filter(pl.element().str.len_chars() > 0)).list.unique().list.head(MAX_WORDS)


def _side(pairs, key, word_col, n):
    """Per row: min / mean best-partner similarity, number of unmatched
    words and length of the longest unmatched word, for words of one side."""
    best = pairs.group_by(["row", key]).agg(pl.col("sim").max(), pl.col(word_col).first().str.len_chars().alias("len"))
    agg = best.group_by("row").agg(
        pl.col("sim").min().alias("mn"),
        pl.col("sim").mean().alias("mean"),
        (pl.col("sim") < MISS).sum().alias("miss"),
        pl.when(pl.col("sim") < MISS).then(pl.col("len")).otherwise(0).max().alias("miss_len"),
    )
    out = {k: np.full(n, -1.0, dtype=np.float32) for k in ("mn", "mean", "miss", "miss_len")}
    r = agg["row"].to_numpy()
    for k in out:
        out[k][r] = agg[k].to_numpy().astype(np.float32)
    return out


def _vocab_side(P, vocab, n):
    """Record-side words that differ from their best S1 partner: the largest
    log S1-document-frequency among the unmatched ones and among the
    near-miss ("typo-looking", MISS <= sim < 100) ones. A typo is almost
    never a real S1 name word; a swapped-in decoy word often is ("Martin"
    -> "Murray", "ZA" -> "ZB")."""
    best = P.group_by(["row", "ib"]).agg(pl.col("sim").max(), pl.col("wb").first())
    best = best.join(vocab, left_on="wb", right_on="w", how="left").with_columns(pl.col("ldf").fill_null(0.0))
    agg = best.group_by("row").agg(
        pl.when(pl.col("sim") < MISS).then(pl.col("ldf")).otherwise(-1.0).max().alias("miss_vocab"),
        pl.when((pl.col("sim") >= MISS) & (pl.col("sim") < 100)).then(pl.col("ldf")).otherwise(-1.0).max().alias("typo_vocab"),
    )
    out = {k: np.full(n, -1.0, dtype=np.float32) for k in ("miss_vocab", "typo_vocab")}
    r = agg["row"].to_numpy()
    for k in out:
        out[k][r] = agg[k].to_numpy().astype(np.float32)
    return out


def align(a_lists, b_lists, prefix, vocab=None):
    """a_lists / b_lists: pl.Series of list[str], same length. Returns a dict
    of float32 feature arrays; -1 where either side has no words.
    vocab: optional (w, ldf) frame of S1 name-word log document frequencies."""
    n = len(a_lists)
    row = pl.Series("row", np.arange(n, dtype=np.int64))
    A = pl.DataFrame([row, _words(a_lists).alias("wa")]).explode("wa").drop_nulls().with_row_index("ia")
    B = pl.DataFrame([row, _words(b_lists).alias("wb")]).explode("wb").drop_nulls().with_row_index("ib")
    P = A.join(B, on="row")
    P = P.with_columns(pl.Series("sim", process.cpdist(P["wa"].to_list(), P["wb"].to_list(), scorer=fuzz.ratio, workers=-1).astype(np.float32)))
    a = _side(P, "ia", "wa", n)
    b = _side(P, "ib", "wb", n)
    feats = {}
    for side, d in (("a", a), ("b", b)):
        for k, v in d.items():
            feats[f"{prefix}_{k}_{side}"] = v
    both = (a["miss"] > 0) & (b["miss"] > 0)
    feats[f"{prefix}_swap"] = np.where(a["miss"] < 0, -1.0, both.astype(np.float32)).astype(np.float32)
    if vocab is not None:
        for k, v in _vocab_side(P, vocab, n).items():
            feats[f"{prefix}_{k}"] = v
    return feats


def align_cols(prefix, with_vocab=False):
    cols = [f"{prefix}_{k}_{s}" for s in ("a", "b") for k in ("mn", "mean", "miss", "miss_len")] + [f"{prefix}_swap"]
    return cols + ([f"{prefix}_miss_vocab", f"{prefix}_typo_vocab"] if with_vocab else [])


ALIGN_COLS = align_cols("tn", with_vocab=True) + align_cols("ts")


def name_vocab(s1_text):
    """log(1 + number of S1 records whose core name contains the word)."""
    return (
        s1_text.select(pl.col("name_core").str.split(" ").list.unique().alias("w")).explode("w")
        .filter(pl.col("w").str.len_chars() > 0).group_by("w").len()
        .select("w", pl.col("len").log1p().cast(pl.Float32).alias("ldf"))
    )


def add_align_features(df, s1_text, other_text, vocab=None, chunk=2_000_000):
    """df: rows with source1_entity_id / entity_id. *_text: text_table()
    frames (need name_core and street). vocab: name_vocab() of the country's
    FULL S1 set (defaults to s1_text's). Returns df with ALIGN_COLS added."""
    if vocab is None:
        vocab = name_vocab(s1_text)
    s1 = s1_text.select(pl.col("entity_id").alias("source1_entity_id"), pl.col("name_core").str.split(" ").alias("c1"), pl.col("street").alias("s1"))
    ot = other_text.select("entity_id", pl.col("name_core").str.split(" ").alias("c2"), pl.col("street").alias("s2"))
    parts = []
    for start in range(0, df.height, chunk):
        d = df.slice(start, chunk)
        t = d.select("source1_entity_id", "entity_id").join(s1, on="source1_entity_id", how="left", maintain_order="left").join(ot, on="entity_id", how="left", maintain_order="left")
        f = align(t["c1"], t["c2"], "tn", vocab)
        f.update(align(t["s1"], t["s2"], "ts"))
        parts.append(d.with_columns([pl.Series(k, v) for k, v in f.items()]))
    return pl.concat(parts)
