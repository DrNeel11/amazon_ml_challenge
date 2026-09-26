"""TF-IDF nearest-neighbour blocking over two independent views.

Each record becomes two sparse, L2-normalized, binary-TF x IDF vectors:

* **name view** — consonant-skeleton word keys plus character trigrams of
  the whole skeletonized name with spaces removed. The skeleton (drop inner
  vowels, collapse doubled letters, fold ph/f, c/k/q, w/v, z/s, x/ks, ...)
  maps the garbled output of transliterating a native-script name back onto
  the English name's key: "ddaaynaamik ttredding" and "dynamic trading" both
  become "dnmk trdng", "hri eksportts" and "hari exports" both become
  "hr eksprts". Trigrams over the concatenation match domain-style names
  ("abrsyndicate.com" vs "abr syndicate") and absorb single-character typos.
* **address view** — skeletonized address words, digit runs, and whole
  house-number tokens ("28/3/4", "b/119", "e/1/9/19") which are far more
  distinctive than the individual numbers they contain.

For every S1 record, the top-K most cosine-similar S2 (separately S3)
records are taken *per view* and unioned. Keeping the views separate
matters: when one side's address is missing, a combined vector lets
same-locality neighbours outrank an exact name match, and when the name is
replaced by junk, a combined vector lets same-name neighbours outrank an
exact address match.

Why this replaced the earlier inverted-index / frequency-cap blocking: names
here are built from a limited word bank, so "distinctive-looking" tokens
routinely have document frequency in the hundreds or thousands. A hard cap
either discards them (recall collapses — 48-82% measured at every cap
setting tried) or keeps them (candidate volume explodes). IDF weighting keeps
every token but down-weights common ones smoothly, and top-K per view bounds
each entity's candidate list directly — which is also what the challenge
rewards.

The S1 x S2 product is computed in row chunks with an immediate per-row
top-K reduction, so peak memory is one chunk's product regardless of corpus
size. Only features with 2 <= df <= max_df enter the product (df == 1 can
never form a pair; very high df features like state names make the product
dense for almost no ranking signal) — but every feature still counts toward
each document's L2 norm.
"""
import numpy as np
import polars as pl
import scipy.sparse as sp

from normalize import LEGAL_SUFFIXES

_EMPTY = pl.lit([], dtype=pl.List(pl.String))
_DIGRAPHS = [("ph", "f"), ("gh", "g"), ("kh", "k"), ("bh", "b"), ("dh", "d"), ("th", "t"),
             ("sh", "s"), ("ch", "k"), ("ck", "k"), ("jh", "j")]
_LETTERS = [("c", "k"), ("q", "k"), ("x", "ks"), ("z", "s"), ("w", "v"), ("y", "i")]
_HOUSE_RE = r"\b(?:[a-z]?[\-/]?\d+(?:\s?[\-/]\s?\d+)+[a-z]?|[a-z]\s?[\-/]?\d+[a-z]?)"
_LEADING_ZEROS = r"(^|/|[a-z])0+(\d)"


def skeleton_expr(expr):
    """Vectorized consonant skeleton of an already lowercase ascii string."""
    for a, b in _DIGRAPHS:
        expr = expr.str.replace_all(a, b, literal=True)
    for a, b in _LETTERS:
        expr = expr.str.replace_all(a, b, literal=True)
    expr = expr.str.replace_all(r"\B[aeiou]", "")
    for ch in "bdfghjklmnprstvaeiou0123456789k":
        expr = expr.str.replace_all(ch + "{2,}", ch)
    return expr


def _skel_word(w):
    return pl.select(skeleton_expr(pl.lit(w))).item()


# Legal/generic words, in skeleton form, plus the skeletons their common
# transliterated spellings collapse to ("praaivett" -> prvt, "limittedd" -> lmtd).
_STOP_SKEL = sorted(
    {_skel_word(w) for w in LEGAL_SUFFIXES if w.isalpha()}
    | {"prvt", "lmtd", "lmt", "pr", "l", "km", "v", "ms", "m", "s", "in"}
)


def _bigrams(list_expr, prefix):
    """Adjacent-pair tokens: individually common words are often jointly rare."""
    return list_expr.list.eval(
        (pl.lit(prefix) + pl.element() + pl.lit("_") + pl.element().shift(-1)).drop_nulls()
    )


_MAX_DEL = 12


def _deletions(list_expr, prefix, min_len):
    """Each word plus every single-character deletion of it (SymSpell trick).

    Two words within one edit (insert/delete/substitute/transpose) share at
    least one variant ("hunhger" -> "hunger", "cosby"/"corby" -> "coby"),
    and variants are about as rare as the words themselves, so unlike
    character n-grams they stay selective enough for the sparse product.
    """
    e = pl.element()
    variants = pl.concat_list([e] + [e.str.slice(0, i) + e.str.slice(i + 1) for i in range(_MAX_DEL)])
    return (
        list_expr.list.eval(pl.element().filter(pl.element().str.len_chars() >= min_len))
        .list.eval(variants.explode())
        .list.eval(pl.lit(prefix) + pl.element())
    )


def _name_skel():
    return skeleton_expr(pl.col("name_clean").fill_null("")).str.split(" ").list.eval(
        pl.element().filter((pl.element().str.len_chars() >= 2) & ~pl.element().is_in(_STOP_SKEL))
    )


def _addr_digits():
    return pl.col("digit_tokens").fill_null(_EMPTY).list.eval(
        pl.element().str.replace_all(_LEADING_ZEROS, "$1$2")
    ).list.unique()


def _name_tokens():
    raw = pl.col("name_tokens").fill_null(_EMPTY)
    skel = _name_skel()
    return [
        raw.list.eval(pl.lit("n|") + pl.element()),
        _bigrams(raw, "m|"),
        skel.list.eval(pl.lit("w|") + pl.element()),
        _deletions(skel, "e|", 3),
        _bigrams(skel, "k|"),
        pl.concat_list([pl.lit("c|") + skel.list.join("")]).list.eval(
            pl.element().filter(pl.element().str.len_chars() >= 5)
        ),
    ]


def _addr_tokens():
    house = (
        pl.col("business_address").fill_null("").str.to_lowercase().str.extract_all(_HOUSE_RE)
        .list.eval(
            pl.element().str.replace_all(r"\s", "").str.replace_all("-", "/")
            .str.replace_all(_LEADING_ZEROS, "$1$2")
        )
    )
    seq = pl.col("addr_tokens").fill_null(_EMPTY).list.eval(
        pl.element().str.replace_all(_LEADING_ZEROS, "$1$2")
    )
    words = seq.list.eval(pl.element().filter(~pl.element().str.contains(r"^\d+$")))
    digits = _addr_digits()
    return [
        words.list.eval(pl.lit("a|") + pl.element()),
        words.list.eval(pl.lit("s|") + skeleton_expr(pl.element())),
        _bigrams(seq, "b|"),
        digits.list.eval(pl.lit("d|") + pl.element()),
        house.list.eval(pl.lit("h|") + pl.element()),
    ]


def _list_view(parts_fn):
    """A view as a long (entity_id, tok) frame, one row per distinct token."""
    def view(lf):
        return (
            lf.select("entity_id", pl.concat_list(parts_fn()).list.unique().alias("tok"))
            .explode("tok")
            .drop_nulls("tok")
        )
    return view


def _cross_view(lf):
    """Name word x address number pairs.

    Names repeat across unrelated businesses (limited word bank) and many
    businesses share a street, so neither view alone identifies a record
    whose name is common and whose address is truncated to a house number
    and a city. The pair ("blue" in the name, "302" in the address) is rare.
    Built as a join of the two exploded lists on entity_id (vectorized,
    unlike a per-row Python outer product).
    """
    base = lf.select("entity_id", _name_skel().list.unique().alias("w"), _addr_digits().alias("d"))
    a = base.select("entity_id", "w").explode("w").drop_nulls("w")
    b = base.select("entity_id", "d").explode("d").drop_nulls("d")
    return a.join(b, on="entity_id").select(
        "entity_id", (pl.lit("x|") + pl.col("w") + pl.lit("@") + pl.col("d")).alias("tok")
    )


VIEWS = {
    "name": _list_view(_name_tokens),
    "addr": _list_view(_addr_tokens),
    "all": _list_view(lambda: _name_tokens() + _addr_tokens()),
    "cross": _cross_view,
}

_VIEW_INPUT_COLS = ["entity_id", "name_clean", "name_tokens", "addr_tokens", "digit_tokens", "business_address"]


def build_vocab(view, doc_lfs, max_df):
    """Token table: tok -> idf, col (col = -1 when excluded from the product)."""
    n_docs = sum(lf.select(pl.len()).collect().item() for lf in doc_lfs)
    vocab = (
        pl.concat([view(lf) for lf in doc_lfs])
        .group_by("tok")
        .len()
        .collect(engine="streaming")
    )
    vocab = vocab.with_columns(
        (np.log(n_docs) - pl.col("len").cast(pl.Float64).log()).cast(pl.Float32).alias("idf")
    )
    in_product = (pl.col("len") >= 2) & (pl.col("len") <= max_df)
    vocab = vocab.with_columns(
        pl.when(in_product).then(in_product.cast(pl.Int32).cum_sum() - 1).otherwise(-1).alias("col")
    )
    n_cols = int(vocab["col"].max()) + 1
    return vocab.select("tok", "idf", "col"), n_cols


def build_matrix(view, lf, vocab, n_cols, doc_chunk=300_000):
    """Returns (entity_ids, CSR matrix n_docs x n_cols, float32).

    Row i corresponds to entity_ids[i]; rows follow ``lf``'s order.
    """
    docs = lf.select(_VIEW_INPUT_COLS).collect(engine="streaming")
    ids = docs["entity_id"]
    n = docs.height
    vocab_lf = vocab.lazy()
    rows_l, idf_l, cols_l = [], [], []
    for start in range(0, n, doc_chunk):
        part = docs.slice(start, doc_chunk).with_columns(
            (pl.int_range(pl.len(), dtype=pl.Int32) + start).alias("_row")
        )
        ex = (
            view(part.lazy())
            .join(part.lazy().select("entity_id", "_row"), on="entity_id")
            .join(vocab_lf, on="tok", how="inner")
            .select("_row", "idf", "col")
            .collect()
        )
        rows_l.append(ex["_row"].to_numpy())
        idf_l.append(ex["idf"].to_numpy())
        cols_l.append(ex["col"].to_numpy())
    del docs
    rows = np.concatenate(rows_l)
    idf = np.concatenate(idf_l)
    cols = np.concatenate(cols_l)
    norm = np.sqrt(np.bincount(rows, weights=idf.astype(np.float64) ** 2, minlength=n))
    norm[norm == 0] = 1.0
    w = (idf / norm[rows]).astype(np.float32)
    keep = cols >= 0
    m = sp.csr_matrix((w[keep], (rows[keep], cols[keep])), shape=(n, n_cols), dtype=np.float32)
    return ids, m


def topk_neighbors(A, BT, k, chunk=2000):
    """For each row of A, the k highest-scoring columns of A @ BT.

    Yields (row_idx, col_idx, score) numpy arrays per chunk.
    """
    n = A.shape[0]
    for start in range(0, n, chunk):
        C = (A[start : start + chunk] @ BT).tocsr()
        if C.nnz == 0:
            continue
        indptr = C.indptr
        row = np.repeat(np.arange(C.shape[0], dtype=np.int32), np.diff(indptr))
        order = np.lexsort((-C.data, row))
        pos = np.arange(len(order)) - indptr[row[order]]
        sel = order[pos < k]
        yield (row[sel] + start).astype(np.int32), C.indices[sel], C.data[sel]
