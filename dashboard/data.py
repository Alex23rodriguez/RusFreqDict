"""Data access for the dashboard.

Everything the dashboard queries goes through here, so the caching and the
query shapes live in one place.

The full table is 1.4M rows and 210 MB in memory. The dashboard only ever
browses the top slice, so two things are cached:

* ``table`` -- the full table, for exact lookups and corpus statistics
* ``browse`` -- the top 20,000 words, which is what the explorer browses.
  Filtering and sorting inside it is roughly twelve times faster than on the
  full table.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_DIR / "assets"
DATA_PATH = ASSETS_DIR / "data.parquet"
ENRICHMENT_PATH = ASSETS_DIR / "enrichment.parquet"
CACHE_DIR = PROJECT_DIR / "data" / "cache"

# The size of the browsable slice.
BROWSE_SIZE = 20_000

# Columns the explorer table shows, in order.
BROWSE_COLUMNS = [
    "lemma",
    "pos",
    "rank",
    "ipm",
    "doc_freq",
    "syllables",
    "gloss_en",
    "is_cognate",
    "in_anki",
    "known",
]

# Columns the word-insights panel shows.
INSIGHT_COLUMNS = [
    "lemma",
    "pos",
    "ipm",
    "cd_score",
    "doc_freq",
    "rank",
    "cd_rank",
    "gloss_en",
    "ipa",
    "syllables",
    "length",
    "is_function_word",
    "is_cognate",
    "cognate_langs",
    "cognates",
    "root",
    "base_word",
    "morpheme",
    "morpheme_type",
    "related_words",
    "morphemes",
    "examples",
    "etymology_source",
    "etymology_text",
    "freq_pushkin",
    "freq_wikipedia",
    "freq_opensub",
    "freq_podcast",
]


def load_table() -> pl.DataFrame:
    """The full frequency table, loaded from parquet."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found -- run `uv run python build.py` first"
        )
    return pl.read_parquet(DATA_PATH)


def load_known_words() -> set[str]:
    """The lemmas the user has marked as known in the dashboard."""
    from dashboard.known import KnownStore

    return KnownStore().all()


def load_browse(size: int = BROWSE_SIZE) -> pl.DataFrame:
    """The top ``size`` words, in rank order."""
    table = load_table()
    return table.head(size).select(BROWSE_COLUMNS + [
        c for c in table.columns if c not in BROWSE_COLUMNS
    ])


def load_enrichment() -> pl.DataFrame:
    """Etymological enrichment: cognates, roots, derivations, examples.

    Kept in its own file rather than joined onto the main table, because
    the list-valued columns are large and only the top slice has entries.
    """
    if not ENRICHMENT_PATH.exists():
        return pl.DataFrame(
            {
                "lemma": [],
                "is_cognate": [],
                "cognate_langs": [],
                "cognates": [],
                "root": [],
                "base_word": [],
                "morpheme": [],
                "morpheme_type": [],
                "related_words": [],
                "morphemes": [],
                "examples": [],
                "etymology_source": [],
                "etymology_text": [],
                "cognate_en": [],
                "cognate_es": [],
                "cognate_fr": [],
                "cognate_de": [],
                "cognate_it": [],
            }
        )
    return pl.read_parquet(ENRICHMENT_PATH)


def load_families() -> pl.DataFrame:
    """Morpheme and root families with their member words."""
    path = CACHE_DIR / "families.parquet"
    if not path.exists():
        return pl.DataFrame(
            {"kind": [], "family": [], "members": []},
            schema={
                "kind": pl.String,
                "family": pl.String,
                "members": pl.List(pl.String),
            },
        )
    return pl.read_parquet(path)


def load_bases() -> pl.DataFrame:
    """Base word -> derived word, inverted from the etymology templates."""
    path = CACHE_DIR / "bases.parquet"
    if not path.exists():
        return pl.DataFrame(
            {"base_word": [], "base_key": [], "derived": [], "morpheme": []},
            schema={
                "base_word": pl.String,
                "base_key": pl.String,
                "derived": pl.String,
                "morpheme": pl.String,
            },
        )
    return pl.read_parquet(path)


def load_morphemes() -> pl.DataFrame:
    """Every distinct affix, with how many words are built on it."""
    path = CACHE_DIR / "morphemes.parquet"
    if not path.exists():
        return pl.DataFrame(
            {"kind": [], "family": [], "count": []},
            schema={"kind": pl.String, "family": pl.String, "count": pl.Int64},
        )
    return pl.read_parquet(path)


def load_anki_words() -> set[str]:
    """Words already in the user's Anki collection.

    Empty until the Anki hookup is wired up; the dashboard reads the file
    rather than the database so it does not need Anki running.
    """
    path = PROJECT_DIR / "data" / "anki_words.txt"
    if not path.exists():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
