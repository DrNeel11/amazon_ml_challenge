"""Candidate-pair generation (blocking) via inverted-index token join.

Strategy: within each country (a true match always shares country — verified
empirically on the training ground truth: 0 mismatches across 7.6M pairs),
join Source-1 records to Source-2/3 records that share a blocking token drawn
from name_tokens or addr_tokens, excluding tokens too frequent corpus-wide to
be a useful key (a per-field document-frequency cutoff).

Names here are combinatorially generated from a limited word bank (e.g.
"nagtech" recurs 213x across India alone) and corrupted heavily (transliteration,
typo scrambling, outright replacement) far more often than addresses are, so a
separate address-token blocking pass is what recovers most of the hard cases:
the street/locality tokens are usually still exact matches even when the name
is unusable. Name and address tokens get independent frequency caps (rather
than one pool with one cutoff) because they have very different volume/
selectivity profiles and pooling them wastes budget — see notes in
eval_blocking.py for the sweep that picked the defaults.

A third blocking pass on shared address digit-tokens (PIN/ZIP codes; house
numbers are excluded by a minimum length) is cheap and catches a few more.
"""
import polars as pl


def _blacklist(country_frames, field, max_df):
    allt = pl.concat([lf.select(field) for lf in country_frames])
    freq = (
        allt.explode(field)
        .drop_nulls()
        .filter(pl.col(field) != "")
        .group_by(field)
        .len()
        .filter(pl.col("len") > max_df)
        .collect(engine="streaming")
    )
    return set(freq[field].to_list())


def token_blacklist(country_frames, max_df=100):
    return _blacklist(country_frames, "name_tokens", max_df)


def addr_token_blacklist(country_frames, max_df=500):
    return _blacklist(country_frames, "addr_tokens", max_df)


def _field_pairs(s1_lf, other_lf, field, blacklist):
    s1e = (
        s1_lf.select("entity_id", field)
        .explode(field)
        .rename({"entity_id": "source1_entity_id", field: "token"})
        .filter((pl.col("token") != "") & (~pl.col("token").is_in(list(blacklist))))
    )
    oe = (
        other_lf.select("entity_id", field)
        .explode(field)
        .rename({field: "token"})
        .filter((pl.col("token") != "") & (~pl.col("token").is_in(list(blacklist))))
    )
    return s1e.join(oe, on="token", how="inner").select(
        "source1_entity_id", "entity_id"
    ).unique()


def digit_blacklist(country_frames, min_len=5, max_df=50):
    """Frequent digit tokens (house/unit numbers) are not usable blocking keys.

    Requiring length >= 5 already drops most house/unit numbers (they are
    overwhelmingly 1-4 digits); the remaining 5+ digit runs are mostly postal
    codes (5-digit US/France ZIP, 6-digit Indian PIN), a handful of which are
    still shared by enough records to need a frequency cap too.
    """
    allt = pl.concat([lf.select("digit_tokens") for lf in country_frames])
    freq = (
        allt.explode("digit_tokens")
        .drop_nulls()
        .filter(
            (pl.col("digit_tokens") != "")
            & (pl.col("digit_tokens").str.len_chars() >= min_len)
        )
        .group_by("digit_tokens")
        .len()
        .filter(pl.col("len") > max_df)
        .collect(engine="streaming")
    )
    return set(freq["digit_tokens"].to_list())


def _digit_token_pairs(s1_lf, other_lf, blacklist, min_len=5):
    s1e = (
        s1_lf.select("entity_id", "digit_tokens")
        .explode("digit_tokens")
        .rename({"entity_id": "source1_entity_id", "digit_tokens": "token"})
        .filter(
            (pl.col("token").str.len_chars() >= min_len)
            & (~pl.col("token").is_in(list(blacklist)))
        )
    )
    oe = (
        other_lf.select("entity_id", "digit_tokens")
        .explode("digit_tokens")
        .rename({"digit_tokens": "token"})
        .filter(
            (pl.col("token").str.len_chars() >= min_len)
            & (~pl.col("token").is_in(list(blacklist)))
        )
    )
    return s1e.join(oe, on="token", how="inner").select(
        "source1_entity_id", "entity_id"
    ).unique()


def build_candidates_for_country(
    s1_lf,
    other_lf,
    name_bl,
    addr_bl=None,
    digit_bl=None,
    use_digit_blocking=True,
    use_addr_blocking=True,
):
    """Union of name-token, address-token, and address-digit-token candidates."""
    parts = [_field_pairs(s1_lf, other_lf, "name_tokens", name_bl)]
    if use_addr_blocking:
        parts.append(_field_pairs(s1_lf, other_lf, "addr_tokens", addr_bl or set()))
    if use_digit_blocking:
        parts.append(_digit_token_pairs(s1_lf, other_lf, digit_bl or set()))
    return pl.concat(parts).unique()
