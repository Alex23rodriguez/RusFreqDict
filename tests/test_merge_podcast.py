"""Podcast word forms are counted under their dictionary form."""

import sys
from pathlib import Path

import polars as pl
import pytest
from pymorphy3 import MorphAnalyzer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import build
import merge_podcast_forms as mpf


def small_table() -> pl.DataFrame:
    """A table from before the fix, with a row per podcast word form."""
    rows = pl.read_parquet(build.DATA_PATH).filter(
        pl.col("lemma").is_in(["любить", "апельсин"]))
    forms = rows.filter(pl.col("lemma") == "любить").with_columns(
        *[pl.lit(0).cast(rows.schema[c]).alias(c)
          for c in ("ipm_pushkin", "ipm_wikipedia", "ipm_opensub")])
    table = pl.concat([
        rows,
        forms.with_columns(pl.lit("люблю").alias("lemma")),
        forms.with_columns(pl.lit("Скажу").alias("lemma")),
    ])
    return table.with_columns(
        pl.col("lemma").replace_strict(
            {"любить": 2, "люблю": 11, "Скажу": 3}, default=0,
            return_dtype=pl.Int64).alias("freq_podcast"))


def test_forms_and_capitals_are_summed():
    lemmas, counts = build.lemmatise_surface_counts(
        [("люблю", 11), ("Любит", 2), ("любить", 1)], MorphAnalyzer())
    assert set(lemmas) == {"любить"} and sum(counts) == 14


def test_merge_moves_counts_and_keeps_the_total():
    before = small_table()
    after = mpf.merge(before)
    got = dict(zip(after["lemma"], after["freq_podcast"]))
    assert got["любить"] == 13
    assert got["сказать"] == 3  # had no row of its own
    assert got["апельсин"] == 0
    assert "Скажу" not in got
    assert sum(got.values()) == before["freq_podcast"].sum()
    assert after.schema == before.schema
    assert after["rank"].to_list() == list(range(1, after.height + 1))


def test_an_already_merged_table_is_refused():
    once = mpf.merge(small_table())
    with pytest.raises(SystemExit):
        mpf.merge(once)
