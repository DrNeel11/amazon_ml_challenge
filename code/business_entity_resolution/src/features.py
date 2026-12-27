"""Pairwise features for TF-IDF candidate pairs.

Per pair:
* the four view cosines from candidate generation (name / addr / all / cross),
* string similarities (rapidfuzz, computed with the multi-threaded
  ``process.cpdist`` over whole columns — no Python per-row loop) on the
  cleaned name, its consonant skeleton (robust to transliteration), and the
  cleaned address, including ``partial_ratio`` because one side's address is
  often a truncated fragment of the other's,
* record completeness (lengths; an empty address on either side changes how
  much the other similarities can be trusted),
* context within the S1 entity's own candidate list for this source: the
  pair's rank and its gap to the best candidate under each of the main
  cosines. A true match is usually not just similar but the *most* similar,
* address structure: house-number agreement, digit overlap, and overlap of
  *street-level* words (address words minus the country's very common
  city/region/street-type words). The blended address similarities can't
  tell "same name, same city, different street or house number" — the most
  common decoy — from a true match; these can. -1 marks "not comparable"
  (one side has no digits / no street words). House numbers are themselves
  corrupted in true copies ("12100" -> "1210", "17" -> "1", "7830" -> "7580"),
  so exact equality is complemented by graded similarity: edit distance,
  truncation (one number a prefix of the other) and a digit-string ratio.
"""
import os

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from config import WORK
from normalize import LEGAL_SUFFIXES
from style import STYLE_BASE, STYLE_COLS, style_exprs
from tfidf_blocking import skeleton_expr

VIEW_COS = ["cos_name", "cos_addr", "cos_all", "cos_cross"]
RANKED = ["cos_all", "cos_name", "cos_addr"]

FEATURE_COLS = (
    VIEW_COS
    + ["name_ratio", "name_tsr", "name_tset", "name_partial", "skel_ratio", "skel_tset",
       "core_ratio", "core_tsr", "core_tset", "core_equal",
       "addr_ratio", "addr_tset", "addr_partial",
       "first_num_eq", "num_lev", "num_prefix", "digits_ratio", "digit_jac",
       "street_jac", "street_inter", "core_jac",
       "name_len_1", "name_len_2", "addr_len_1", "addr_len_2", "is_s3", "n_cands"]
    + [f"rk_{c}" for c in RANKED]
    + [f"gap_{c}" for c in RANKED]
    + STYLE_COLS
    + ["lf_eq", "lf_conflict", "lf_n1", "lf_n2"]
)

# Record-level "real corrupted copy" score from copy_model.py (out-of-fold on
# train). Used whenever copy_model.py has written its scores for this WORK.
COPY_SCORES = f"{WORK}/copy_scores.parquet"
USE_COPY = os.path.exists(COPY_SCORES)
if USE_COPY:
    FEATURE_COLS = FEATURE_COLS + ["rec_copy"]
_copy_cache = []


def _copy_scores():
    if not _copy_cache:
        _copy_cache.append(pl.read_parquet(COPY_SCORES))
    return _copy_cache[0]

# Legal forms (LLC / Inc / Pvt Ltd / SARL / SAS / SCI ...), canonicalised.
# Stripped from the core name as noise, but true copies keep the form: same
# form in 98.7% of US / 84% of India matched pairs (when both carry one) vs
# 52% / 61% of hard non-matches, and 99.2% of confident France pairs — where
# the form is often the only difference between S1 entities.
LEGAL_FORMS = {
    "inc": "inc", "incorporated": "inc", "llc": "llc", "llp": "llp", "lp": "lp", "ltd": "ltd",
    "limited": "ltd", "corp": "corp", "corporation": "corp", "co": "co", "company": "co", "plc": "plc",
    "pc": "pc", "pa": "pa", "pllc": "pllc", "pvt": "pvt", "private": "pvt", "opc": "opc",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "sa": "sa", "eurl": "eurl", "sci": "sci",
    "snc": "snc", "ei": "ei",
}


def legal_forms_expr(expr):
    return (
        expr.fill_null("").str.split(" ")
        .list.eval(pl.element().replace_strict(LEGAL_FORMS, default=None)).list.drop_nulls()
        .list.unique().list.sort()
    )

# Words injected into S2/S3 names by the corruption process: measured on
# train pairs, each appears in the S2/S3 name but not in the matched S1 name
# 90-100% of the time (prefixes "Mr"/"Shri"/"Dr", DBA/FKA wrappers, ".com",
# "Center"/"[Partners]" suffixes). Stripped from BOTH sides for the
# "core name" features so they neither hide a match nor fake one.
NAME_NOISE = {
    "com", "www", "center", "centre", "service", "services", "the", "incorporated",
    "sri", "srii", "shri", "shrii", "smt", "mr", "mrs", "ms", "dr", "dba", "doing", "business",
    "formerly", "known", "as", "aka", "fka", "nee", "id", "district", "authority",
    "partner", "partners", "m", "s", "d", "b", "a", "k", "f",
}
_CORE_STOP = sorted(NAME_NOISE | {w for w in LEGAL_SUFFIXES if w.isalpha()})
# Letter-for-digit swaps not covered by preprocessing ("6roup", "6lobal").
_EXTRA_LEET = [("6", "g"), ("9", "g")]


def core_name_expr(expr, stop=None):
    fixed = pl.element()
    for d, c in _EXTRA_LEET:
        fixed = fixed.str.replace_all(d, c, literal=True)
    return (
        expr.fill_null("").str.split(" ")
        .list.eval(
            pl.when(pl.element().str.contains(r"[a-z]") & pl.element().str.contains(r"\d"))
            .then(fixed).otherwise(pl.element())
        )
        .list.eval(pl.element().filter(
            (pl.element().str.len_chars() > 0) & ~pl.element().is_in(stop or _CORE_STOP)
            & ~pl.element().str.contains(r"^\d+$")
        ))
        .list.join(" ")
    )


# France (test only, no training labels): names are built from a small
# template vocabulary of generic words ("Pornic Club", "Calais Amicale",
# "Tribu Centre EI") and the France copies swap them freely — "Pantheon
# Centre SARL | 7341 Rue Pierre de Roubaix" -> "Pantheon Loisirs SARL | 7341
# RUE PIERRE DE ROUBAIX", "Lycée Dame" -> "LYCÉE DAME FRANCE". The India/US
# model reads a swapped word as the decoy signature, so for France the core
# name keeps only the distinctive words (full-name features still see the
# generic ones). A name made only of generic words keeps its normal core.
FR_GENERIC = {
    "club", "amicale", "ecole", "maison", "centre", "comite", "union", "sportive", "amis",
    "primaire", "parents", "pharmacie", "maternelle", "association", "college", "federation",
    "fetes", "institut", "anciens", "compagnie", "cie", "societe", "sante", "groupe", "foyer",
    "agricole", "danse", "ets", "etablissements", "fils", "freres", "associes", "france",
    "loisirs", "patrimoine", "lycee", "holding", "participations", "developpement",
    "international", "services", "conseil", "cabinet", "atelier", "immobilier", "sport",
    "culture", "education", "formation", "gestion", "hospitalier", "clinique", "ehpad",
}
# The French corruption drops the template word and appends a noise suffix
# ("Roubaix Loisirs SAS" -> "Roubaix SAS Groupe", "Nantes Club SAS" -> "Nantes
# SAS Et Fils", "Dassistance & Cie" -> "DASSISTANCE & COMPAGNIE") — the French
# counterpart of the US "Center"/"Services" additions in NAME_NOISE. Only these
# suffix words are stripped from the France core; the template words (club,
# amicale, sportive, ...) stay, because they separate real French twins
# ("Pornic Club" vs "Pornic Amicale" at different addresses). Stripping all
# generic words (FR_GENERIC) collapsed those twins and made France less certain.
FR_NOISE = {
    "fils", "freres", "groupe", "developpement", "cie", "compagnie", "associes", "france",
    "holding", "participations", "international", "services", "et", "societe",
}
_CORE_STOP_FR = sorted(set(_CORE_STOP) | FR_NOISE)


def core_name_by_country(name_col="name_clean", country_col="country"):
    base = core_name_expr(pl.col(name_col))
    fr = core_name_expr(pl.col(name_col), _CORE_STOP_FR)
    return pl.when((pl.col(country_col) == "France") & (fr != "")).then(fr).otherwise(base)


_EMPTY = pl.lit([], dtype=pl.List(pl.String))
COMMON_ADDR_DF = 1000


def common_addr_words(s1_lf, min_df=COMMON_ADDR_DF):
    """Address words shared by >= min_df S1 records of a country: city,
    region and street-type words, which say nothing about *which* street."""
    return (
        s1_lf.select(pl.col("addr_tokens").list.unique().explode().alias("w"))
        .drop_nulls().group_by("w").len().filter(pl.col("len") >= min_df)
        .collect()["w"].to_list()
    )


def text_table(lf, common_words=()):
    digits = pl.col("digit_tokens").fill_null(_EMPTY).list.eval(
        pl.element().str.replace(r"^0+(\d)", "$1")
    )
    return lf.select(
        "entity_id",
        *style_exprs("sty_"),
        pl.col("name_clean").fill_null(""),
        pl.col("addr_clean").fill_null(""),
        skeleton_expr(pl.col("name_clean").fill_null("")).alias("name_skel"),
        core_name_by_country().alias("name_core"),
        digits.list.unique().alias("digits"),
        digits.list.first().alias("first_num"),
        pl.col("addr_tokens").fill_null(_EMPTY).list.eval(
            pl.element().filter(~pl.element().str.contains(r"^\d+$") & ~pl.element().is_in(list(common_words)))
        ).list.unique().alias("street"),
    )


def _scores(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1).astype(np.float32)


def _jaccard(a, b):
    inter = pl.col(a).list.set_intersection(pl.col(b)).list.len()
    union = pl.col(a).list.set_union(pl.col(b)).list.len()
    comparable = (pl.col(a).list.len() > 0) & (pl.col(b).list.len() > 0)
    return (
        pl.when(comparable).then(inter / union).otherwise(-1.0).cast(pl.Float32),
        pl.when(comparable).then(inter).otherwise(-1).cast(pl.Float32),
    )


def list_context(df):
    """Rank and gap-to-best per S1 entity. ``df`` must be grouped by
    source1_entity_id in contiguous runs (tfidf_candidates writes it sorted)."""
    grp = (pl.col("source1_entity_id") != pl.col("source1_entity_id").shift()).fill_null(True).cum_sum()
    g = df.select(grp.alias("g"))["g"].to_numpy()
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    sizes = np.diff(np.r_[starts, len(g)])
    out = {"n_cands": np.repeat(sizes, sizes).astype(np.float32)}
    for c in RANKED:
        v = df[c].to_numpy()
        order = np.lexsort((-v, g))
        rank = np.empty(len(v), dtype=np.float32)
        rank[order] = np.arange(len(v)) - np.repeat(starts, sizes) + 1
        best = np.maximum.reduceat(v, starts)
        out[f"rk_{c}"] = rank
        out[f"gap_{c}"] = (np.repeat(best, sizes) - v).astype(np.float32)
    return out


def _legal_form_cols():
    f1, f2 = legal_forms_expr(pl.col("name_clean")), legal_forms_expr(pl.col("name_clean_2"))
    n1, n2 = f1.list.len(), f2.list.len()
    both = (n1 > 0) & (n2 > 0)
    return [
        pl.when(both).then((f1.list.join(" ") == f2.list.join(" ")).cast(pl.Float32)).otherwise(-1.0).cast(pl.Float32).alias("lf_eq"),
        pl.when(both).then((f1.list.set_intersection(f2).list.len() == 0).cast(pl.Float32)).otherwise(-1.0).cast(pl.Float32).alias("lf_conflict"),
        n1.cast(pl.Float32).alias("lf_n1"),
        n2.cast(pl.Float32).alias("lf_n2"),
    ]


def add_features(cand, s1_text, other_text, is_s3):
    """cand: candidate pairs with cos_* and list_context() columns (any row
    subset — the context columns must have been computed on the full list)."""
    df = (
        cand.join(s1_text, left_on="source1_entity_id", right_on="entity_id", how="left", maintain_order="left")
        .join(other_text, on="entity_id", how="left", suffix="_2", maintain_order="left")
    )
    n1, n2 = df["name_clean"].to_list(), df["name_clean_2"].to_list()
    k1, k2 = df["name_skel"].to_list(), df["name_skel_2"].to_list()
    a1, a2 = df["addr_clean"].to_list(), df["addr_clean_2"].to_list()
    c1, c2 = df["name_core"].to_list(), df["name_core_2"].to_list()
    f1 = df["first_num"].fill_null("").to_list()
    f2 = df["first_num_2"].fill_null("").to_list()
    num_missing = (df["first_num"].is_null() | df["first_num_2"].is_null()).to_numpy()
    num_lev = process.cpdist(f1, f2, scorer=Levenshtein.distance, workers=-1).astype(np.float32)
    num_lev[num_missing] = -1
    num_prefix = df.select(
        pl.col("first_num").str.starts_with(pl.col("first_num_2"))
        | pl.col("first_num_2").str.starts_with(pl.col("first_num"))
    ).to_series().fill_null(False).cast(pl.Float32).to_numpy().copy()
    num_prefix[num_missing] = -1
    d1 = df["digits"].list.join(" ").fill_null("").to_list()
    d2 = df["digits_2"].list.join(" ").fill_null("").to_list()
    digits_ratio = _scores(d1, d2, fuzz.token_sort_ratio)
    digits_ratio[(df["digits"].list.len() == 0).to_numpy() | (df["digits_2"].list.len() == 0).to_numpy()] = -1
    core_sorted_eq = (
        df.select(
            pl.col("name_core").str.split(" ").list.sort().list.join(" ")
            == pl.col("name_core_2").str.split(" ").list.sort().list.join(" ")
        ).to_series().cast(pl.Float32).to_numpy()
    )
    feats = {
        "num_lev": num_lev,
        "num_prefix": num_prefix,
        "digits_ratio": digits_ratio,
        "core_ratio": _scores(c1, c2, fuzz.ratio),
        "core_tsr": _scores(c1, c2, fuzz.token_sort_ratio),
        "core_tset": _scores(c1, c2, fuzz.token_set_ratio),
        "core_equal": core_sorted_eq,
        "name_ratio": _scores(n1, n2, fuzz.ratio),
        "name_tsr": _scores(n1, n2, fuzz.token_sort_ratio),
        "name_tset": _scores(n1, n2, fuzz.token_set_ratio),
        "name_partial": _scores(n1, n2, fuzz.partial_ratio),
        "skel_ratio": _scores(k1, k2, fuzz.ratio),
        "skel_tset": _scores(k1, k2, fuzz.token_set_ratio),
        "addr_ratio": _scores(a1, a2, fuzz.ratio),
        "addr_tset": _scores(a1, a2, fuzz.token_set_ratio),
        "addr_partial": _scores(a1, a2, fuzz.partial_ratio),
        "is_s3": np.full(df.height, 1.0 if is_s3 else 0.0, dtype=np.float32),
    }
    ctx_cols = ["n_cands"] + [f"rk_{c}" for c in RANKED] + [f"gap_{c}" for c in RANKED]
    if USE_COPY:
        df = df.join(_copy_scores(), on="entity_id", how="left", maintain_order="left")
    digit_jac, _ = _jaccard("digits", "digits_2")
    street_jac, street_inter = _jaccard("street", "street_2")
    df = df.with_columns(
        pl.col("name_core").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique().alias("_ct1"),
        pl.col("name_core_2").str.split(" ").list.eval(pl.element().filter(pl.element() != "")).list.unique().alias("_ct2"),
    )
    core_jac, _ = _jaccard("_ct1", "_ct2")
    return df.select(
        "source1_entity_id",
        "entity_id",
        *VIEW_COS,
        *ctx_cols,
        pl.when(pl.col("first_num").is_null() | pl.col("first_num_2").is_null()).then(-1.0)
        .otherwise((pl.col("first_num") == pl.col("first_num_2")).cast(pl.Float32))
        .cast(pl.Float32).alias("first_num_eq"),
        digit_jac.alias("digit_jac"),
        street_jac.alias("street_jac"),
        street_inter.alias("street_inter"),
        core_jac.alias("core_jac"),
        pl.col("name_clean").str.len_chars().cast(pl.Float32).alias("name_len_1"),
        pl.col("name_clean_2").str.len_chars().cast(pl.Float32).alias("name_len_2"),
        pl.col("addr_clean").str.len_chars().cast(pl.Float32).alias("addr_len_1"),
        pl.col("addr_clean_2").str.len_chars().cast(pl.Float32).alias("addr_len_2"),
        *_legal_form_cols(),
        *([pl.col("rec_copy").fill_null(0.0)] if USE_COPY else []),
        *[pl.col(f"sty_{k}").alias(f"s1s_{k}") for k in STYLE_BASE],
        *[pl.col(f"sty_{k}_2").alias(f"rs_{k}") for k in STYLE_BASE],
    ).with_columns([pl.Series(k, v) for k, v in feats.items()])
