"""Learn a native-script-word -> English-word dictionary from training pairs.

Names in this dataset come from a limited word bank, and a native-script
name is a word-by-word rendering of its English counterpart ("Sunrise
Ventures Private Limited" <-> "సన్‌రైజ్ వెంచర్స్ ప్రైవేట్ లిమిటెడ్"). Generic
transliteration (unidecode) garbles these into strings that no longer match
the English ("snraij vencrs"), which was the single largest remaining source
of blocking misses on India. Aligning the words of matched train pairs by
position (only when both names have the same word count) and keeping each
native word's dominant English counterpart recovers the exact English word.

Uses only the provided training data (no external lookup). Output:
D:/ml_amazon_work/translit_dict.parquet with columns (native, english).
"""
import polars as pl

PP = "D:/ml_amazon_work/pp"
GT = "../../../dataset/train/train_ground_truth.tsv"
OUT = "D:/ml_amazon_work/translit_dict.parquet"
MIN_COUNT = 2
MIN_SHARE = 0.6


def words_expr(col):
    return (
        pl.col(col).fill_null("").str.to_lowercase().str.split(" ")
        .list.eval(pl.element().str.replace_all(r"[^\p{L}\p{M}\p{N}]", ""))
        .list.eval(pl.element().filter(pl.element().str.len_chars() > 0))
    )


def main():
    gt = (
        pl.scan_csv(GT, separator="\t", infer_schema_length=0)
        .select("source1_entity_id", pl.col("matched_entity_ids").str.split(",").alias("mid"))
        .explode("mid")
        .drop_nulls()
    )
    s1 = pl.scan_parquet(f"{PP}/train_s1/*.parquet").select(
        pl.col("entity_id").alias("source1_entity_id"), words_expr("business_name").alias("eng")
    )
    others = pl.concat(
        [pl.scan_parquet(f"{PP}/train_{s}/*.parquet").select("entity_id", "business_name") for s in ("s2", "s3")]
    ).filter(pl.col("business_name").str.contains(r"[^\x00-\x7f]"))
    others = others.select(pl.col("entity_id").alias("mid"), words_expr("business_name").alias("nat"))

    pairs = (
        gt.join(others, on="mid", how="inner")
        .join(s1, on="source1_entity_id", how="inner")
        .filter(pl.col("nat").list.len() == pl.col("eng").list.len())
        .select("nat", "eng")
        .explode(["nat", "eng"])
        .filter(pl.col("nat").str.contains(r"[^\x00-\x7f]"))
        .group_by("nat", "eng")
        .len()
        .collect(engine="streaming")
    )
    totals = pairs.group_by("nat").agg(pl.col("len").sum().alias("total"))
    best = (
        pairs.sort("len", descending=True)
        .group_by("nat", maintain_order=True)
        .first()
        .join(totals, on="nat")
        .filter((pl.col("len") >= MIN_COUNT) & (pl.col("len") / pl.col("total") >= MIN_SHARE))
        .select(pl.col("nat").alias("native"), pl.col("eng").alias("english"), "len", "total")
    )
    best.select("native", "english").write_parquet(OUT)
    print(f"aligned word pairs: {pairs['len'].sum()}  distinct native words: {totals.height}  kept: {best.height}")
    print(f"coverage of aligned native-word occurrences: {best['total'].sum() / totals['total'].sum():.4f}")
    print(best.sort("total", descending=True).head(25))


if __name__ == "__main__":
    main()
