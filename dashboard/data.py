"""Data access for the dashboard.

Everything the dashboard queries goes through here, so the caching and the
query shapes live in one place.

The full table is 1.4M rows and 210 MB in memory. The dashboard only ever
browses the top slice, so two things are cached:

* ``table`` -- the full table, for exact lookups and corpus statistics
* ``browse`` -- the words in the top 5,000 of any source, which is what the
  explorer browses.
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

# The browse list holds every word in the top N of at least one source.
TOP_PER_SOURCE = 5_000

# Source name -> its per-million column. The podcast and the Wiktionary list
# need their own handling; see top_words_by_source().
CORPUS_COLUMNS = {
    "Children's lit.": "ipm_pushkin",
    "Wikipedia": "ipm_wikipedia",
    "Subtitles": "ipm_opensub",
}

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


def _podcast_by_lemma(table: pl.DataFrame) -> pl.DataFrame:
    """The podcast counts, summed per dictionary form.

    Unlike the other corpora, the podcast is stored in the table by surface
    form ("люблю", "Москвы"), so its rows cannot be ranked as they are.
    """
    from pymorphy3 import MorphAnalyzer

    morph = MorphAnalyzer()
    forms = table.filter(pl.col("freq_podcast") > 0).select("lemma", "freq_podcast")
    return (
        forms.with_columns(
            pl.Series(
                "lemma",
                [morph.parse(form.lower())[0].normal_form for form in forms["lemma"]],
                dtype=pl.String,
            )
        )
        .group_by("lemma")
        .agg(pl.col("freq_podcast").sum().alias("score"))
        .join(table.select("lemma", "rank"), on="lemma")
    )


def top_words_by_source(
    table: pl.DataFrame, size: int = TOP_PER_SOURCE
) -> dict[str, set[str]]:
    """The ``size`` most common words of each source.

    Ties are broken by the overall rank. The podcast is small, so many of its
    words share the same count.
    """
    scores = {
        name: table.filter(pl.col(column) > 0).select(
            "lemma", "rank", pl.col(column).alias("score")
        )
        for name, column in CORPUS_COLUMNS.items()
    }
    scores["Podcast"] = _podcast_by_lemma(table)
    top = {
        name: set(
            frame.sort(["score", "rank"], descending=[True, False])
            .head(size)["lemma"]
        )
        for name, frame in scores.items()
    }
    # The Wiktionary appendix is a ranked list with no counts.
    top["Wiktionary"] = set(
        table.filter(pl.col("rank_wiktionary") <= size)["lemma"]
    )
    return top


def load_browse(size: int = TOP_PER_SOURCE) -> pl.DataFrame:
    """Every word in the top ``size`` of at least one source, in rank order."""
    table = load_table()
    words = set().union(*top_words_by_source(table, size).values())
    return table.filter(pl.col("lemma").is_in(list(words))).sort("rank").select(
        BROWSE_COLUMNS + [c for c in table.columns if c not in BROWSE_COLUMNS]
    )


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
