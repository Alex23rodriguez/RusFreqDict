"""Merge the podcast's word forms into dictionary forms, in an existing table.

Tables built before this was fixed in build.py count "люблю" and "любить"
separately in the podcast. A full build fixes that too, but it needs the raw
downloads and several GB of memory. This does only the podcast step, then
scores and ranks the words with the same code as build.py.

Run it once per table. Merging twice would go wrong for a few words, because
the lemmatiser turns some dictionary forms into others ("йога" into "йог"), so
a table that is already merged is refused.

    python scripts/merge_podcast_forms.py --output /tmp/new.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl
from pymorphy3 import MorphAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build  # noqa: E402

COUNTS = ["freq_podcast", "freq_wikipedia", "freq_opensub", "amount", "amount_pushkin"]


def new_rows(lemmas: list[str], table: pl.DataFrame, morph: MorphAnalyzer) -> pl.DataFrame:
    """Rows for dictionary forms that so far existed only as inflected forms."""
    functions = set(table.filter(pl.col("is_function_word"))["pos"].unique())
    rows = []
    for lemma in lemmas:
        pos = build.pos_from_tag(morph.parse(lemma)[0].tag)
        rows.append({
            "lemma": lemma, "pos": pos, "is_function_word": pos in functions,
            "length": len(lemma), "syllables": build.count_syllables(lemma),
        })
    frame = pl.DataFrame(rows, schema={
        k: table.schema[k] for k in ("lemma", "pos", "is_function_word", "length", "syllables")
    })
    zero = ["ipm_pushkin", "ipm_wikipedia", "ipm_opensub", "freq_pushkin", "cd_score",
            "doc_freq", *COUNTS]
    flags = [c for c, t in table.schema.items() if t == pl.Boolean and c != "is_function_word"]
    frame = frame.with_columns(
        *[pl.lit(0).cast(table.schema[c]).alias(c) for c in zero],
        *[pl.lit(False).alias(c) for c in flags],
    )
    # Glosses and pronunciation, if Wiktionary has the word.
    cache = build.DATA_DIR / "cache" / "kaikki.parquet"
    if cache.exists():
        extra = ["gloss_en", "ipa", "audio"]
        frame = frame.join(
            pl.read_parquet(cache, columns=["lemma", *extra]).unique("lemma"),
            on="lemma", how="left")
    return frame


def merge(table: pl.DataFrame) -> pl.DataFrame:
    morph = MorphAnalyzer()
    spoken = table.filter(pl.col("freq_podcast") > 0)
    lemmas, counts = build.lemmatise_surface_counts(
        list(zip(spoken["lemma"], spoken["freq_podcast"])), morph)
    moved = sum(form != lemma for form, lemma in zip(spoken["lemma"], lemmas))
    if moved < 0.1 * spoken.height:
        raise SystemExit("The podcast forms in this table are already merged.")
    podcast = pl.DataFrame({"lemma": lemmas, "merged": counts}).group_by("lemma").agg(
        pl.col("merged").sum())
    total = podcast["merged"].sum()

    missing = sorted(set(podcast["lemma"]) - set(table["lemma"]))
    if missing:
        table = pl.concat([table, new_rows(missing, table, morph)], how="diagonal")
    table = (
        # Tied words are ranked in row order, so keep the order they had.
        table.sort("cd_rank", nulls_last=True)
        .join(podcast, on="lemma", how="left", maintain_order="left")
        .with_columns(
            pl.col("merged").fill_null(0).cast(table.schema["freq_podcast"]).alias("freq_podcast"))
        .drop("merged", "rank", "freq", "cd_rank")
        .with_columns((pl.col("freq_podcast") / total * 1_000_000).alias("ipm_podcast"))
    )
    # An inflected form that only the podcast had is now empty.
    table = build.blend(table).filter(pl.col("ipm") > 0)
    table = table.with_columns(pl.col("ipm").log10().round(3).alias("log"))
    return build.rank_words(table).select(build.COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=build.DATA_PATH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = pl.read_parquet(args.input)
    after = merge(before)
    after.write_parquet(args.output)
    print(f"{before.height:,} -> {after.height:,} words, written to {args.output}")


if __name__ == "__main__":
    main()
