"""France address/name normalization patch (v10), applied in place to the
preprocessed test parquet parts (France rows only).

Mined from confident France pairs: S1 addresses carry the REGION
("Hauts-de-France", "Nouvelle-Aquitaine", "Pays de la Loire") while ~26% of
S2/S3 copies carry the DEPARTEMENT instead ("Nord", "Gironde",
"Loire-Atlantique"), at the start or the end of the address. The token
mismatch looks like an address conflict to every address feature, although
both name the same place (the city is kept). Both are stripped.
Legal forms written with dots ("S.A.S.", "S.A.R.L.") are cleaned to single
letters ("s a s"); they are glued back ("sas") so they match the bare form.

  python fr_patch.py            # patches <PP>/test_s{1,2,3}; backup in <PP>_bak
"""
import os
import shutil

import polars as pl

from config import PP
from normalize import LEGAL_SUFFIXES

AREAS = ["hauts de france", "nouvelle aquitaine", "pays de la loire", "pas de calais", "loire atlantique",
         "gironde", "nord", "somme", "aisne", "oise", "vendee", "maine et loire", "sarthe", "mayenne",
         "landes", "dordogne", "pyrenees atlantiques", "lot et garonne", "charente maritime", "charente",
         "deux sevres", "vienne", "haute vienne", "correze", "creuse"]
_ALT = "|".join(sorted(AREAS, key=len, reverse=True))
_HEAD = rf"^(?:{_ALT})\s+"
_TAIL = rf"\s+(?:{_ALT})$"


def strip_areas(expr):
    expr = expr.str.replace_all(r"number\s+", "")  # "No 5" / "N° 5" marker on copies only
    return expr.str.replace(_HEAD, "").str.replace(_TAIL, "").str.replace(_TAIL, "").str.strip_chars()


def glue_letters(expr):
    for n in (4, 3, 2):
        pat = r"\b" + r" ".join([r"([a-z])"] * n) + r"\b"
        expr = expr.str.replace_all(pat, "".join(f"${i}" for i in range(1, n + 1)))
    return expr


def patch(df):
    fr = pl.col("country") == "France"
    legal = list(LEGAL_SUFFIXES)
    df = df.with_columns(
        pl.when(fr).then(strip_areas(pl.col("addr_clean"))).otherwise(pl.col("addr_clean")).alias("addr_clean"),
        pl.when(fr).then(glue_letters(pl.col("name_clean"))).otherwise(pl.col("name_clean")).alias("name_clean"),
    )
    return df.with_columns(
        pl.when(fr).then(pl.col("addr_clean").str.extract_all(r"\d+")).otherwise(pl.col("digit_tokens")).alias("digit_tokens"),
        pl.when(fr).then(pl.col("name_clean").str.split(" ").list.eval(
            pl.element().filter((pl.element().str.len_chars() >= 2) & (~pl.element().is_in(legal))))
        ).otherwise(pl.col("name_tokens")).alias("name_tokens"),
        pl.when(fr).then(pl.col("addr_clean").str.split(" ").list.eval(
            pl.element().filter(pl.element().str.len_chars() >= 3))
        ).otherwise(pl.col("addr_tokens")).alias("addr_tokens"),
    )


if __name__ == "__main__":
    for s in ("s1", "s2", "s3"):
        d, bak = f"{PP}/test_{s}", f"{PP}_bak/test_{s}"
        if not os.path.exists(bak):
            shutil.copytree(d, bak)
        n_changed = 0
        for f in sorted(os.listdir(bak)):
            if not f.endswith(".parquet"):
                continue
            src = pl.read_parquet(f"{bak}/{f}")
            out = patch(src)
            n_changed += (out["addr_clean"] != src["addr_clean"]).sum() + (out["name_clean"] != src["name_clean"]).sum()
            out.write_parquet(f"{d}/{f}")
        print(s, "changed fields", n_changed, flush=True)
