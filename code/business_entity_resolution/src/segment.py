"""Split glued-together name words using the Source-1 name vocabulary.

About 4.5% of Source-2/3 names are web-style handles of the business name
("carpentersunionlocal.com", "INDIACUTENGINEERING.COM", "@laughlinsupreme",
"fpamritsarcom"). After cleaning they are a single token that shares no word
with the Source-1 name, so word-level blocking cannot retrieve them: they
were 27% of all blocking misses on validation, although once retrieved the
classifier matches them fine.

An out-of-vocabulary token is re-split into the cheapest sequence of Source-1
name words (unigram cost -log p(word) plus a per-piece penalty — Viterbi
word segmentation). Single-letter pieces are allowed at a high cost so that
initials survive ("ttraders" -> "t traders", "fpamritsarcom" -> "f p amritsar
com"). A token is only replaced when every piece is a vocabulary word and the
split is not dominated by tiny pieces, so ordinary typos ("ptrivae") are left
alone. Typos do sometimes split into rare real words ("prisate" -> "pris
ate"), so segmentation is only attempted where gluing actually happens: names
carrying a web token (com / www / net / org), single-token names (handles),
and any token of LONG_TOKEN+ characters.
"""
import math

import polars as pl

MIN_TOKEN_LEN = 7
MIN_COUNT = 2
PIECE_PENALTY = 3.0
SINGLE_LETTER_COST = 12.0
MAX_PIECE = 24
MIN_AVG_PIECE = 3.5
EXTRA_WORDS = ("com", "www", "net", "org", "in", "co", "formerly", "known", "aka", "fka", "dba")
WEB_TOKENS = ("com", "www", "net", "org")
LONG_TOKEN = 13


class Segmenter:
    def __init__(self, counts):
        """counts: dict word -> number of S1 names containing it."""
        self.vocab = {w: c for w, c in counts.items() if c >= MIN_COUNT and len(w) >= 2 and w.isalpha()}
        for w in EXTRA_WORDS:
            self.vocab.setdefault(w, 1000)
        total = sum(self.vocab.values())
        self.cost = {w: -math.log(c / total) + PIECE_PENALTY for w, c in self.vocab.items()}
        self.cache = {}

    def split(self, tok):
        """Return the segmented string, or None to keep the token as is."""
        if tok in self.cache:
            return self.cache[tok]
        res = None
        if len(tok) >= MIN_TOKEN_LEN and tok.isalpha() and tok not in self.vocab:
            n = len(tok)
            best = [0.0] + [math.inf] * n
            back = [0] * (n + 1)
            for i in range(1, n + 1):
                for j in range(max(0, i - MAX_PIECE), i):
                    if best[j] == math.inf:
                        continue
                    piece = tok[j:i]
                    c = self.cost.get(piece)
                    if c is None:
                        if i - j != 1:
                            continue
                        c = SINGLE_LETTER_COST
                    if best[j] + c < best[i]:
                        best[i], back[i] = best[j] + c, j
            if best[n] < math.inf:
                pieces, i = [], n
                while i > 0:
                    pieces.append(tok[back[i]:i])
                    i = back[i]
                pieces.reverse()
                singles = sum(len(p) == 1 for p in pieces)
                if len(pieces) >= 2 and n / len(pieces) >= MIN_AVG_PIECE and singles <= 2:
                    res = " ".join(pieces)
        self.cache[tok] = res
        return res


def s1_name_counts(s1_paths):
    """Document frequency of each cleaned S1 name word, over the given S1
    preprocessed parquet globs."""
    lf = pl.concat([pl.scan_parquet(p).select("name_clean") for p in s1_paths])
    df = (
        lf.select(pl.col("name_clean").str.split(" ").list.unique().alias("w")).explode("w")
        .group_by("w").len().collect()
    )
    return dict(zip(df["w"].to_list(), df["len"].to_list()))


def segment_names(name_clean: pl.Series, seg: Segmenter) -> pl.Series:
    """Apply the segmenter to every token of a cleaned-name column."""
    toks = name_clean.fill_null("").str.split(" ")
    glued = pl.DataFrame({"t": toks}).select(
        pl.col("t").list.eval(pl.element().is_in(list(WEB_TOKENS))).list.any()
        | (pl.col("t").list.len() == 1)
    ).to_series()
    cand = pl.concat([
        toks.filter(glued).explode(),
        toks.explode().filter(toks.explode().str.len_chars() >= LONG_TOKEN),
    ]).drop_nulls().unique()
    old, new = [], []
    for t in cand.to_list():
        s = seg.split(t)
        if s is not None:
            old.append(t)
            new.append(s)
    if not old:
        return name_clean
    mapping = pl.DataFrame({"o": old, "n": new})
    frame = pl.DataFrame({"t": toks, "g": glued}).with_row_index("r").explode("t")
    out = (
        frame.join(mapping, left_on="t", right_on="o", how="left", maintain_order="left")
        .with_columns(
            pl.when(pl.col("g") | (pl.col("t").str.len_chars() >= LONG_TOKEN)).then(pl.coalesce("n", "t"))
            .otherwise(pl.col("t")).alias("t")
        )
        .group_by("r", maintain_order=True).agg(pl.col("t").str.join(" "))
    )
    return out["t"].alias(name_clean.name)
