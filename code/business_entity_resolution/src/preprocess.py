"""Vectorized (polars) preprocessing of a source TSV into normalized columns.

Only the transliteration step (non-ASCII -> approximate Latin, via
``text-unidecode``) runs in Python, and only on the subset of rows that
actually contain non-ASCII characters. Everything else (lowercasing,
punctuation stripping, abbreviation expansion, tokenizing) is done with
polars' vectorized string/list expressions so this scales to millions of
rows.
"""
import re
import polars as pl
from text_unidecode import unidecode

from normalize import LEGAL_SUFFIXES, ADDR_ABBREV
from segment import Segmenter, s1_name_counts, segment_names

_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")


def _translit_column(series: pl.Series) -> pl.Series:
    vals = series.fill_null("").to_list()
    out = [
        unidecode(v) if v and _NON_ASCII_RE.search(v) else v
        for v in vals
    ]
    return pl.Series(series.name, out)


def _clean_expr(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9\s]", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def _expand_abbrev(expr: pl.Expr, table=None) -> pl.Expr:
    for abbr, full in (table or ADDR_ABBREV).items():
        expr = expr.str.replace_all(rf"\b{abbr}\b", full)
    return expr


# French street-type abbreviations. Applied only to records whose country is
# France: "St" means "Saint" there ("St Nazaire") but "Street" in the US, and
# single letters like "r" (rue) would be misread elsewhere. Keyed by the
# country label, so any other country keeps the default table unchanged.
FR_ADDR_ABBREV = {
    **{k: v for k, v in ADDR_ABBREV.items() if k not in ("st", "str", "dr", "ct", "cir", "hwy", "pkwy", "ln")},
    "st": "saint", "ste": "sainte", "r": "rue", "bd": "boulevard", "bld": "boulevard", "bvd": "boulevard",
    "pl": "place", "imp": "impasse", "ch": "chemin", "che": "chemin", "rte": "route", "fg": "faubourg",
    "fbg": "faubourg", "sq": "square", "all": "allee", "res": "residence", "qu": "quai", "crs": "cours",
    "pass": "passage", "lot": "lotissement", "zi": "zone industrielle", "za": "zone artisanale",
}


_FR_NAME_STOP = r"\b(de|du|des|la|le|les|l|d|et|au|aux|en)\b"


def _strip_fr_articles(expr: pl.Expr) -> pl.Expr:
    """French articles/prepositions in names ("Maison de la Santé", "Club du
    Chasse") are pure noise for matching; France records only."""
    return pl.when(pl.col("country") == "France").then(
        expr.str.replace_all(_FR_NAME_STOP, " ").str.replace_all(r"\s+", " ").str.strip_chars()
    ).otherwise(expr)


def _expand_abbrev_by_country(expr: pl.Expr) -> pl.Expr:
    return pl.when(pl.col("country") == "France").then(_expand_abbrev(expr, FR_ADDR_ABBREV)).otherwise(
        _expand_abbrev(expr)
    )


_ORDINAL_WORDS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
# Digit-for-letter substitutions seen in corrupted names ("K0lkata", "De1hi",
# "8arbershop", "5ky"); only applied to words mixing letters and digits.
_LEET = [("0", "o"), ("1", "l"), ("3", "e"), ("4", "a"), ("5", "s"), ("7", "t"), ("8", "b")]


_TEEN_ORDINALS = ["eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth",
                  "seventeenth", "eighteenth", "nineteenth"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_TENS_ORDINALS = ["twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth"]


def _normalize_ordinals(expr: pl.Expr) -> pl.Expr:
    # "40th"/"40rd"/"23st" all mean the same street number here, and so does
    # "fourth" vs "4th" or "Twenty First" vs "21st"; drop the (often
    # corrupted) suffix and spell as digits. Compound forms go first.
    expr = expr.str.replace_all(r"\b(\d+)(st|nd|rd|th)\b", "$1")
    for t, tens in enumerate(_TENS, start=2):
        for u, w in enumerate(_ORDINAL_WORDS[:9], start=1):
            expr = expr.str.replace_all(rf"\b{tens} {w}\b", str(10 * t + u))
    for i, w in enumerate(_TEEN_ORDINALS, start=11):
        expr = expr.str.replace_all(rf"\b{w}\b", str(i))
    for t, w in enumerate(_TENS_ORDINALS, start=2):
        expr = expr.str.replace_all(rf"\b{w}\b", str(10 * t))
    for i, w in enumerate(_ORDINAL_WORDS, start=1):
        expr = expr.str.replace_all(rf"\b{w}\b", str(i))
    return expr


def _deleet(expr: pl.Expr) -> pl.Expr:
    fixed = pl.element()
    for d, c in _LEET:
        fixed = fixed.str.replace_all(d, c, literal=True)
    return expr.str.split(" ").list.eval(
        pl.when(pl.element().str.contains(r"[a-z]") & pl.element().str.contains(r"\d"))
        .then(fixed)
        .otherwise(pl.element())
    ).list.join(" ")


def _map_native_words(expr: pl.Expr, name_dict: pl.DataFrame) -> pl.Expr:
    """Replace native-script name words with their learned English word.

    ``name_dict`` comes from build_translit_dict.py (learned from train
    pairs); unknown words pass through unchanged and are transliterated by
    unidecode afterwards.
    """
    keys = name_dict["native"]
    vals = name_dict["english"]
    return expr.fill_null("").str.split(" ").list.eval(
        pl.element()
        .str.to_lowercase()
        .str.replace_all(r"[^\p{L}\p{M}\p{N}]", "")
        .replace_strict(keys, vals, default=pl.element())
    ).list.join(" ")


def load_source(path: str) -> pl.DataFrame:
    return pl.read_csv(path, separator="\t", infer_schema_length=0)


def preprocess(df: pl.DataFrame, name_dict: pl.DataFrame | None = None, seg=None) -> pl.DataFrame:
    """Add normalized name/address/token columns to a raw source dataframe.

    seg: optional segment.Segmenter, applied to the cleaned names (Source 2/3
    only — Source-1 names are clean and are what the vocabulary comes from).
    """
    name_src = df["business_name"]
    if name_dict is not None:
        name_src = df.select(_map_native_words(pl.col("business_name"), name_dict))["business_name"]
    df = df.with_columns(
        _translit_column(name_src).alias("_name_ascii"),
        _translit_column(df["business_address"]).alias("_addr_ascii"),
    )
    df = df.with_columns(
        _strip_fr_articles(_deleet(_clean_expr("_name_ascii"))).alias("name_clean"),
        _expand_abbrev_by_country(_normalize_ordinals(_clean_expr("_addr_ascii"))).alias("addr_clean"),
    )
    if seg is not None:
        df = df.with_columns(segment_names(df["name_clean"], seg))
    legal = list(LEGAL_SUFFIXES)
    df = df.with_columns(
        pl.col("name_clean").str.split(" ").alias("_name_tok_all"),
        pl.col("addr_clean").str.split(" ").alias("_addr_tok_all"),
        pl.col("addr_clean").str.extract_all(r"\d+").alias("digit_tokens"),
    )
    df = df.with_columns(
        pl.col("_name_tok_all")
        .list.eval(pl.element().filter((pl.element().str.len_chars() >= 2) & (~pl.element().is_in(legal))))
        .alias("name_tokens"),
        pl.col("_addr_tok_all")
        .list.eval(pl.element().filter(pl.element().str.len_chars() >= 3))
        .alias("addr_tokens"),
    )
    df = df.drop(["_name_ascii", "_addr_ascii", "_name_tok_all", "_addr_tok_all"])
    return df


def preprocess_to_parquet(path: str, out_dir: str, name_dict=None, chunk_size: int = 300_000, seg=None) -> int:
    """Stream a source TSV through preprocessing in bounded-memory chunks.

    Writes ``out_dir/part-0000.parquet``, ``part-0001.parquet``, ... and
    returns the total row count. Keeping each chunk small bounds peak memory
    regardless of the source file's total size, which matters here since the
    machine has limited free RAM relative to the ~5M-row source files.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.startswith("part-") and f.endswith(".parquet"):
            os.remove(os.path.join(out_dir, f))

    lf = pl.scan_csv(path, separator="\t", infer_schema_length=0)
    total = 0
    for i, chunk in enumerate(lf.collect_batches(chunk_size=chunk_size)):
        out = preprocess(chunk, name_dict, seg)
        out.write_parquet(os.path.join(out_dir, f"part-{i:04d}.parquet"))
        total += out.height
    return total


# S1 first: the segmenter's vocabulary is built from the cleaned S1 names.
SOURCES = [(split, s) for s in ("s1", "s2", "s3") for split in ("train", "test")]


if __name__ == "__main__":
    # Run build_translit_dict.py once against a first (dictionary-less)
    # preprocessing pass before this, so native-script names are mapped.
    import sys, time
    from config import DATASET, WORK
    work = sys.argv[1] if len(sys.argv) > 1 else WORK
    dict_path = f"{work}/translit_dict.parquet"
    import os
    name_dict = pl.read_parquet(dict_path) if os.path.exists(dict_path) else None
    seg = None
    for split, s in SOURCES:
        t = time.time()
        if s != "s1" and seg is None:
            seg = Segmenter(s1_name_counts([f"{work}/pp/{sp}_s1/*.parquet" for sp in ("train", "test")]))
        n = preprocess_to_parquet(
            f"{DATASET}/{split}/{split}_source{s[1]}.tsv", f"{work}/pp/{split}_{s}", name_dict,
            seg=seg if s != "s1" else None,
        )
        print(f"{split}_{s}: {n} rows ({time.time() - t:.1f}s)", flush=True)
