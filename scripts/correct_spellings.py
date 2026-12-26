"""Apply build.py's SPELLINGS to an existing table, without a full rebuild.

Running it on a table that is already corrected changes nothing.

    python scripts/correct_spellings.py --output /tmp/new.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build  # noqa: E402
import sources  # noqa: E402

DETAILS = ["gloss_en", "ipa", "audio", "rank_wiktionary", "pos_wiktionary"]


def details() -> pl.DataFrame:
    """Meaning, pronunciation and Wiktionary rank for the corrected words."""
    words = pl.DataFrame({"lemma": list(build.SPELLINGS.values())})
    kaikki = pl.read_parquet(
        build.DATA_DIR / "cache" / "kaikki.parquet",
        columns=["lemma", "gloss_en", "ipa", "audio"]).unique("lemma")
    wiktionary = pl.DataFrame(
        sources.parse_wiktionary(build.DATA_DIR / "raw" / "wiktionary.txt")
    ).group_by("lemma").agg(
        pl.col("rank").min().alias("rank_wiktionary"),
        pl.col("pos").first().alias("pos_wiktionary"))
    return words.join(kaikki, on="lemma", how="left").join(
        wiktionary, on="lemma", how="left")


def correct(table: pl.DataFrame, extra: pl.DataFrame) -> pl.DataFrame:
    old, new = list(build.SPELLINGS), list(build.SPELLINGS.values())
    if not table["lemma"].is_in(old).any():
        return table
    # Tied words are ranked in row order, so keep the order they had.
    table = table.sort("cd_rank", nulls_last=True)
    touched = table["lemma"].is_in(old + new)
    rows = table.filter(touched)

    summed = [c for c in table.columns
              if c.startswith(("freq_", "ipm_")) or c in
              ("amount", "amount_pushkin", "doc_freq", "cd_score")]
    flags = [c for c, t in table.schema.items()
             if t == pl.Boolean and c != "is_function_word"]
    fixed = (
        rows.with_columns(pl.col("lemma").replace(build.SPELLINGS))
        .group_by("lemma", maintain_order=True)
        .agg(pl.col(summed).sum(), pl.col(flags).any(),
             pl.col("pos", "is_function_word").first())
        .with_columns(
            pl.col("lemma").str.len_chars().alias("length"),
            pl.col("lemma").map_elements(
                build.count_syllables, return_dtype=pl.Int64).alias("syllables"))
        .join(extra.select("lemma", *DETAILS), on="lemma", how="left")
    )
    fixed = fixed.cast({c: table.schema[c] for c in fixed.columns})
    table = pl.concat([table.filter(~touched), fixed], how="diagonal")
    table = build.blend(table.drop("rank", "freq", "cd_rank"))
    table = table.with_columns(pl.col("ipm").log10().round(3).alias("log"))
    return build.rank_words(table).select(build.COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=build.DATA_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = pl.read_parquet(args.input)
    after = correct(before, details())
    after.write_parquet(args.output)
    print(f"{before.height:,} -> {after.height:,} words, written to {args.output}")


if __name__ == "__main__":
    main()
