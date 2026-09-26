"""Second-stage, sibling-aware re-scoring.

Stage 1 scores each (S1, candidate) pair in isolation. Its rank/gap-to-best
features quietly assume one match per S1 entity, but an S1 entity has ~2
matches in S2 *and* ~2 in S3 (train ground truth) — so a genuine second copy
gets pushed down by the first. Stage 2 fixes that with the siblings' stage-1
scores: every true match of an S1 entity is a noisy copy of the same
business, so a weak candidate that closely resembles the entity's strongest
*other* candidate is very likely a match too, while one that resembles
nothing else in the list is likely a coincidence.

Per candidate (only candidates with stage-1 prob >= P_MIN are carried; the
rest are certain negatives and are dropped):
  p1, its rank within the S1 entity's list (both sources together), the best
  and second-best *other* sibling p1, how many siblings are confident, and
  string similarity between this candidate and its best other sibling (the
  "reference"), plus that reference's p1 — together with all stage-1
  features.

Stage-1 probabilities for training rows come from 2-fold out-of-fold models
(entity-level folds) so stage 2 never trains on optimistic in-sample
scores; validation and test use the average of the two fold models, which
keeps their p1 distribution consistent with the out-of-fold one.
"""
import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from features import FEATURE_COLS, common_addr_words, text_table
from token_align import ALIGN_COLS, add_align_features, name_vocab

P_MIN = 0.01
CONF = 0.5
# Rival features need every S1 entity that could claim a record to be
# present; only valid once train candidates cover 100% of train S1 entities
# (tfidf_candidates.TRAIN_S1_FRACTION = 1.0). With a sampled subset the
# rivals are systematically missing at train time but present at test time.
USE_RIVALS = True
RIVAL_COLS = ["n_claim", "rival_best", "claim_rank", "rival_gap"]

S2_COLS = [
    "p1", "p1_rank", "sib_best", "sib_second", "n_conf",
    "ref_p1", "ref_same_src", "ref_name_tset", "ref_name_ratio", "ref_core_tset",
    "ref_addr_tset", "ref_addr_partial",
    "s1_core_dup", "s1_addr_dup", "cand_core_dup", "cand_addr_dup",
]
# Word-alignment features (token_align.py): typo vs. swapped-in decoy word.
# Only computed here, on the few rows that survive the stage-1 filter.
USE_ALIGN = True
# Legal form (LLC / Inc / Pvt Ltd / SARL / SAS / SCI ...). Stripped from the
# core name as noise, yet true copies keep it: same form in 98.7% of US and
# 84% of India matched pairs (both sides carrying one) vs 52% / 61% of hard
# non-matches, and 99.2% of confident France pairs. In France it is often
# the *only* difference between S1 entities ("Entente (France) Groupe" exists
# as SAS, SCI and EURL), so it resolves otherwise identical twins.
LEGAL_FORMS = {
    "inc": "inc", "incorporated": "inc", "llc": "llc", "llp": "llp", "lp": "lp", "ltd": "ltd",
    "limited": "ltd", "corp": "corp", "corporation": "corp", "co": "co", "company": "co", "plc": "plc",
    "pc": "pc", "pa": "pa", "pllc": "pllc", "pvt": "pvt", "private": "pvt", "opc": "opc",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "sa": "sa", "eurl": "eurl", "sci": "sci",
    "snc": "snc", "ei": "ei",
}
FORM_COLS = ["form_eq", "form_conflict", "form_n1", "form_n2", "s1_form_twins"]
STAGE2_FEATURES = (FEATURE_COLS + S2_COLS + (RIVAL_COLS if USE_RIVALS else []) + (ALIGN_COLS if USE_ALIGN else [])
                   + FORM_COLS)


def _forms(col):
    return (
        pl.col(col).fill_null("").str.split(" ")
        .list.eval(pl.element().replace_strict(LEGAL_FORMS, default=None)).list.drop_nulls()
        .list.unique().list.sort()
    )


def form_features(df, s1_text, other_text):
    """form_eq: 1 same set of legal forms, 0 different, -1 either side has
    none. form_conflict: both carry forms and share none. s1_form_twins:
    number of S1 entities with the same core name AND the same forms (the
    twin count that remains once the legal form is taken into account)."""
    f1 = s1_text.select(pl.col("entity_id").alias("source1_entity_id"), _forms("name_clean").alias("_f1"),
                        _core_key("name_core").alias("_ck"))
    tw = f1.filter(pl.col("_ck") != "").group_by("_ck", pl.col("_f1").list.join(" ").alias("_fk")).len().rename({"len": "s1_form_twins"})
    f1 = f1.with_columns(pl.col("_f1").list.join(" ").alias("_fk")).join(tw, on=["_ck", "_fk"], how="left")
    f2 = other_text.select("entity_id", _forms("name_clean").alias("_f2"))
    d = df.join(f1.select("source1_entity_id", "_f1", "s1_form_twins"), on="source1_entity_id", how="left", maintain_order="left")           .join(f2, on="entity_id", how="left", maintain_order="left")
    n1, n2 = pl.col("_f1").list.len().fill_null(0), pl.col("_f2").list.len().fill_null(0)
    both = (n1 > 0) & (n2 > 0)
    inter = pl.col("_f1").list.set_intersection(pl.col("_f2")).list.len()
    return d.with_columns(
        pl.when(both).then((pl.col("_f1").list.join(" ") == pl.col("_f2").list.join(" ")).cast(pl.Float32)).otherwise(-1.0).cast(pl.Float32).alias("form_eq"),
        pl.when(both).then((inter == 0).cast(pl.Float32)).otherwise(-1.0).cast(pl.Float32).alias("form_conflict"),
        n1.cast(pl.Float32).alias("form_n1"),
        n2.cast(pl.Float32).alias("form_n2"),
        pl.col("s1_form_twins").fill_null(0).cast(pl.Float32),
    ).drop("_f1", "_f2")


def _group_stats(keys, p):
    """keys/p sorted by (key, -p). Returns per-row group size, rank (1-based),
    and the best / second-best p of the group."""
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    sizes = np.diff(np.r_[starts, len(p)])
    gs = np.repeat(starts, sizes)
    best = p[gs]
    second = np.repeat(np.where(sizes > 1, p[np.minimum(starts + 1, len(p) - 1)], 0.0), sizes)
    return np.repeat(sizes, sizes), np.arange(len(p)) - gs + 1, best, second


def rival_features(df):
    """How strongly *other* S1 entities claim the same S2/S3 record.

    Each S2/S3 record belongs to at most one S1 entity, so a record that a
    twin S1 entity claims about as strongly is ambiguous; one this entity
    claims far more strongly than anyone else is not.
    """
    df = df.sort(["entity_id", "p1"], descending=[False, True])
    keys = df["entity_id"].to_numpy()
    p = df["p1"].to_numpy()
    size, rank, best, second = _group_stats(keys, p)
    rival_best = np.where(rank == 1, second, best)
    return df.with_columns(
        pl.Series("n_claim", size.astype(np.float32)),
        pl.Series("rival_best", rival_best.astype(np.float32)),
        pl.Series("claim_rank", rank.astype(np.float32)),
        pl.Series("rival_gap", (p - rival_best).astype(np.float32)),
    )


def _core_key(col):
    return pl.col(col).str.split(" ").list.sort().list.join(" ")


def twin_counts(s1_text, other_text):
    """How ambiguous each name/address is across the *whole* S1 reference.

    The reference contains near-twin entities (identical core name, different
    address) and the S2/S3 side contains decoys (an entity's name with a
    different or no address). A candidate whose core name is shared by k S1
    entities is only ~1/k evidence for any one of them. Counted over the full
    S1 set of the split and country — never the sampled subset — so the
    feature means the same thing at train and test time.
    """
    keyed = s1_text.select(
        "entity_id", _core_key("name_core").alias("ck"), pl.col("addr_clean").alias("ak")
    )
    ck = keyed.filter(pl.col("ck") != "").group_by("ck").len().rename({"len": "n_ck"})
    ak = keyed.filter(pl.col("ak") != "").group_by("ak").len().rename({"len": "n_ak"})

    def counts(df, id_name, prefix):
        return (
            df.join(ck, on="ck", how="left").join(ak, on="ak", how="left")
            .select(
                pl.col("entity_id").alias(id_name),
                pl.col("n_ck").fill_null(0).cast(pl.Float32).alias(f"{prefix}_core_dup"),
                pl.col("n_ak").fill_null(0).cast(pl.Float32).alias(f"{prefix}_addr_dup"),
            )
        )

    cand_keyed = other_text.select(
        "entity_id", _core_key("name_core").alias("ck"), pl.col("addr_clean").alias("ak")
    )
    return counts(keyed, "source1_entity_id", "s1"), counts(cand_keyed, "entity_id", "cand")


def _scores(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1).astype(np.float32)


def add_stage2_features(df, s1_text, other_text):
    """df: rows of ONE country, both sources, with p1 and source1_entity_id.

    s1_text / other_text: text_table() rows for that country's full S1 and
    S2+S3 record sets.
    """
    s1_dup, cand_dup = twin_counts(s1_text, other_text)
    df = df.join(s1_dup, on="source1_entity_id", how="left").join(cand_dup, on="entity_id", how="left")
    if USE_ALIGN:
        df = add_align_features(df, s1_text, other_text, vocab=name_vocab(s1_text))
    df = form_features(df, s1_text, other_text)
    if USE_RIVALS:
        df = rival_features(df)
    df = df.sort(["source1_entity_id", "p1"], descending=[False, True])
    g = df["source1_entity_id"]
    p = df["p1"].to_numpy()
    starts = np.flatnonzero(np.r_[True, (g[1:] != g[:-1]).to_numpy()])
    sizes = np.diff(np.r_[starts, len(p)])
    grp_start = np.repeat(starts, sizes)
    pos = np.arange(len(p)) - grp_start                      # 0 = best in group
    best = p[grp_start]
    second = np.where(sizes > 1, p[np.minimum(starts + 1, len(p) - 1)], 0.0)
    second = np.repeat(second, sizes)
    sib_best = np.where(pos == 0, second, best)              # best *other* sibling
    third = np.where(sizes > 2, p[np.minimum(starts + 2, len(p) - 1)], 0.0)
    third = np.repeat(third, sizes)
    sib_second = np.where(pos == 0, third, np.where(pos == 1, third, second))
    conf = (p >= CONF).astype(np.int32)
    n_conf = np.repeat(np.add.reduceat(conf, starts), sizes) - conf

    ref_idx = np.where(pos == 0, np.minimum(grp_start + 1, len(p) - 1), grp_start)
    has_ref = np.repeat(sizes > 1, sizes)
    ids = df["entity_id"]
    ref_ids = ids.gather(ref_idx)

    t = other_text.select("entity_id", "name_clean", "addr_clean", "name_core")
    a = pl.DataFrame({"entity_id": ids}).join(t, on="entity_id", how="left", maintain_order="left")
    b = pl.DataFrame({"entity_id": ref_ids}).join(t, on="entity_id", how="left", maintain_order="left")
    na, nb = a["name_clean"].fill_null("").to_list(), b["name_clean"].fill_null("").to_list()
    ca, cb = a["name_core"].fill_null("").to_list(), b["name_core"].fill_null("").to_list()
    aa, ab = a["addr_clean"].fill_null("").to_list(), b["addr_clean"].fill_null("").to_list()
    mask = has_ref.astype(np.float32)
    same_src = (ids.str.slice(0, 2) == ref_ids.str.slice(0, 2)).to_numpy().astype(np.float32)

    return df.with_columns(
        pl.Series("p1_rank", (pos + 1).astype(np.float32)),
        pl.Series("sib_best", sib_best.astype(np.float32)),
        pl.Series("sib_second", sib_second.astype(np.float32)),
        pl.Series("n_conf", n_conf.astype(np.float32)),
        pl.Series("ref_p1", (p[ref_idx] * mask).astype(np.float32)),
        pl.Series("ref_same_src", same_src * mask),
        pl.Series("ref_name_tset", _scores(na, nb, fuzz.token_set_ratio) * mask),
        pl.Series("ref_name_ratio", _scores(na, nb, fuzz.ratio) * mask),
        pl.Series("ref_core_tset", _scores(ca, cb, fuzz.token_set_ratio) * mask),
        pl.Series("ref_addr_tset", _scores(aa, ab, fuzz.token_set_ratio) * mask),
        pl.Series("ref_addr_partial", _scores(aa, ab, fuzz.partial_ratio) * mask),
    )


def source_texts(pp, split, country, sources):
    """text_table() rows of a split/country's records. Street words exclude
    the country's common city/region words (counted over its full S1 set),
    as in the stage-1 features."""
    def scan(s):
        return pl.scan_parquet(f"{pp}/{split}_{s}/*.parquet").filter(pl.col("country") == country)

    common = common_addr_words(scan("s1"))
    return pl.concat([text_table(scan(s), common).collect() for s in sources])
