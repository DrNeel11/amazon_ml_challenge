"""Record "style" features, computed from the raw (uncleaned) text.

True Source-2/3 copies pass through the generator's corruption step and carry
its fingerprints — doubled spaces, case changes, extra punctuation, native
script, added words — while the unowned records (decoys / other businesses)
look systematically different. On train, a model given *only* these counts
for a single record separates owned from unowned records with AUC 0.77, and
adding them to the pair model raised validation F0.5 by +0.003. Computed for
both sides of the pair (the S1 side gives the reference style).
"""
import polars as pl

STYLE_BASE = ["nl", "al", "anull", "nup", "nlo", "aup", "alo", "nna", "ana", "nd", "ad",
              "np", "ap", "ac", "nw", "aw", "n2s", "a2s"]


def _fold_fr(expr):
    """France only: fold accents (é -> e). Clean French S1 names carry accents
    (15.7% of names, 28.3% of addresses) while India/US S1 text never does, so
    raw non-ASCII counts would put France outside everything the model was
    trained on and read normal French spelling as a corruption fingerprint."""
    folded = expr.str.normalize("NFKD").str.replace_all(r"\p{Mn}", "")
    return pl.when(pl.col("country") == "France").then(folded).otherwise(expr)


def style_exprs(prefix):
    n = _fold_fr(pl.col("business_name").fill_null(""))
    a = _fold_fr(pl.col("business_address").fill_null(""))
    exprs = {
        "nl": n.str.len_chars(), "al": a.str.len_chars(),
        "anull": pl.col("business_address").is_null() | (a == ""),
        "nup": n.str.count_matches(r"[A-Z]"), "nlo": n.str.count_matches(r"[a-z]"),
        "aup": a.str.count_matches(r"[A-Z]"), "alo": a.str.count_matches(r"[a-z]"),
        "nna": n.str.count_matches(r"[^\x00-\x7f]"), "ana": a.str.count_matches(r"[^\x00-\x7f]"),
        "nd": n.str.count_matches(r"\d"), "ad": a.str.count_matches(r"\d"),
        "np": n.str.count_matches(r"[^\w\s]"), "ap": a.str.count_matches(r"[^\w\s]"),
        "ac": a.str.count_matches(","), "nw": n.str.count_matches(" "), "aw": a.str.count_matches(" "),
        "n2s": n.str.count_matches("  "), "a2s": a.str.count_matches("  "),
    }
    return [exprs[k].cast(pl.Float32).alias(f"{prefix}{k}") for k in STYLE_BASE]


STYLE_COLS = [f"s1s_{k}" for k in STYLE_BASE] + [f"rs_{k}" for k in STYLE_BASE]
