"""Give words with "ё" their children's-book counts in an existing table.

build.py does the same in a full rebuild. Running it twice changes nothing.

    python scripts/restore_yo.py --output /tmp/new.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
from pymorphy3 import MorphAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build  # noqa: E402
from spelling import restore_yo  # noqa: E402

COUNTS = ["freq_pushkin", "amount_pushkin", "ipm_pushkin"]


def correct(table: pl.DataFrame, morph) -> pl.DataFrame:
    listed = table.filter(pl.col("ipm_pushkin") > 0)["lemma"].to_list()
    moves = {word: new for word in listed if (new := restore_yo(word, morph)) != word}
    # A word that no other source has would need a new row; leave it to a rebuild.
    present = set(table.filter(pl.col("lemma").is_in(list(moves.values())))["lemma"])
    moves = {word: new for word, new in moves.items() if new in present}
    if not moves:
        return table

    # Tied words are ranked in row order, so keep the order they had.
    table = table.sort("cd_rank", nulls_last=True)
    moved = (
        table.filter(pl.col("lemma").is_in(list(moves)))
        .select(pl.col("lemma").replace(moves), *(pl.col(c).alias(f"{c}_moved") for c in COUNTS))
        .group_by("lemma").sum()
    )
    table = table.join(moved, on="lemma", how="left", maintain_order="left").with_columns(
        (pl.when(pl.col("lemma").is_in(list(moves))).then(0).otherwise(pl.col(c))
         + pl.col(f"{c}_moved").fill_null(0)).cast(table.schema[c]).alias(c)
        for c in COUNTS
    )
    table = build.blend(table.drop("rank", "freq", "cd_rank")).filter(pl.col("ipm") > 0)
    table = table.with_columns(pl.col("ipm").log10().round(3).alias("log"))
    return build.rank_words(table).select(build.COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=build.DATA_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = pl.read_parquet(args.input)
    after = correct(before, MorphAnalyzer())
    after.write_parquet(args.output)
    print(f"{before.height:,} -> {after.height:,} words, written to {args.output}")


if __name__ == "__main__":
    main()
