"""Query helpers for the dashboard.

Each function takes a frame and returns the filtered/sorted result, so the
same logic can be unit-tested without Streamlit in the loop.
"""

from __future__ import annotations

import polars as pl

# Part-of-speech labels, in a sensible display order.
POS_ORDER = [
    "noun",
    "verb",
    "adjective",
    "adverb",
    "adverb",
    "pronoun",
    "particle",
    "preposition",
    "conjunction",
    "numeral",
    "determiner",
    "predicate",
    "proper_noun",
    "interjection",
    "other",
]

COGNATE_LANGS = ["en", "es", "fr", "de", "it"]

COGNATE_LANG_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
}


def filter_browse(
    frame: pl.DataFrame,
    pos: list[str] | None = None,
    cognate_langs: list[str] | None = None,
    min_docs: int = 0,
    max_syllables: int | None = None,
    min_ipm: float = 0.0,
    only_content: bool = False,
    only_anki: bool = False,
    not_anki: bool = False,
    only_known: bool = False,
    not_known: bool = False,
    search: str = "",
    min_rank: int = 1,
) -> pl.DataFrame:
    """Apply every active filter to the browse frame."""
    if pos:
        frame = frame.filter(pl.col("pos").is_in(pos))
    if cognate_langs:
        frame = frame.filter(pl.col("is_cognate"))
        for lang in cognate_langs:
            frame = frame.filter(pl.col(f"cognate_{lang}"))
    if min_rank > 1:
        frame = frame.filter(pl.col("rank") >= min_rank)
    if min_docs:
        frame = frame.filter(pl.col("doc_freq") >= min_docs)
    if max_syllables:
        frame = frame.filter(pl.col("syllables") <= max_syllables)
    if min_ipm:
        frame = frame.filter(pl.col("ipm") >= min_ipm)
    if only_content:
        frame = frame.filter(~pl.col("is_function_word"))
    if only_anki:
        frame = frame.filter(pl.col("in_anki"))
    elif not_anki:
        frame = frame.filter(~pl.col("in_anki"))
    if only_known:
        frame = frame.filter(pl.col("known"))
    elif not_known:
        frame = frame.filter(~pl.col("known"))
    if search:
        needle = search.strip().lower()
        if needle:
            frame = frame.filter(
                pl.col("lemma").str.contains(needle, literal=True)
                | pl.col("gloss_en").str.contains(needle, literal=True)
            )
    return frame


def sort_browse(
    frame: pl.DataFrame, column: str = "rank", descending: bool = False
) -> pl.DataFrame:
    """Sort by a column, with the lemma as a stable tiebreaker."""
    if column not in frame.columns:
        column = "rank"
    return frame.sort(
        [column, "lemma"], descending=[descending, False], nulls_last=True
    )


def family_members(
    families: pl.DataFrame, kind: str, name: str
) -> list[str]:
    """The lemmas belonging to a family."""
    rows = families.filter(
        (pl.col("kind") == kind) & (pl.col("family") == name)
    )
    if rows.height == 0:
        return []
    return rows.get_column("members").to_list()[0]


def derived_from(bases: pl.DataFrame, base: str) -> list[dict]:
    """The words derived from a base word, with the affix used."""
    rows = bases.filter(pl.col("base_key") == base.strip().lower())
    return [
        {"derived": row["derived"], "morpheme": row["morpheme"]}
        for row in rows.select("derived", "morpheme").iter_rows(named=True)
    ]


def cognate_rows(cognates: list[dict]) -> list[dict]:
    """Cognate entries, with the language name filled in."""
    out = []
    for entry in cognates or []:
        lang = entry.get("lang")
        out.append(
            {
                "lang": lang,
                "lang_name": COGNATE_LANG_NAMES.get(lang, lang or ""),
                "word": entry.get("word", ""),
                "gloss": entry.get("gloss", ""),
            }
        )
    return out


def corpus_breakdown(row: dict) -> list[dict]:
    """The per-corpus counts for a word, largest first.

    This is the "why does this word rank here" breakdown: a word can be
    common in Wikipedia but absent from subtitles, and vice versa.
    """
    fields = [
        ("Wikipedia", "freq_wikipedia"),
        ("Subtitles", "freq_opensub"),
        ("Podcast", "freq_podcast"),
        ("Children's lit.", "freq_pushkin"),
    ]
    rows = []
    for label, field in fields:
        value = row.get(field)
        rows.append({"source": label, "count": float(value or 0)})
    rows.sort(key=lambda r: -r["count"])
    return rows

def rerank(
    frame: pl.DataFrame,
    weights: dict[str, float],
    ranking: str = "blend",
    cd_weight: float = 0.5,
) -> pl.DataFrame:
    """Re-rank the table with a new corpus weighting.

    The frequency rank is recomputed from the weighted score rather than
    reused from the stored ``rank`` column -- otherwise moving the sliders
    would change nothing in a blended ranking.
    """
    # The weights are applied to the per-corpus *rates*, not the raw
    # counts. The corpora are wildly different sizes -- the podcast
    # transcript has a few thousand tokens, OpenSubtitles has hundreds of
    # millions -- so weighting raw counts would let one corpus swamp the
    # others no matter what weight it was given. This is the same thing
    # build.py does when it computes the blended `ipm`.
    #
    # A missing corpus count must count as zero, not poison the sum: the
    # podcast corpus only covers about 7,800 words, so `freq_podcast` is
    # null for 99.5% of the table.
    weighted = (
        pl.col("ipm_pushkin").fill_null(0) * weights.get("pushkin", 0.0)
        + pl.col("ipm_wikipedia").fill_null(0) * weights.get("wikipedia", 0.0)
        + pl.col("ipm_opensub").fill_null(0) * weights.get("opensub", 0.0)
        + pl.col("ipm_podcast").fill_null(0) * weights.get("podcast", 0.0)
    ).alias("weighted_ipm")

    out = frame.with_columns(weighted)

    if ranking == "frequency":
        out = out.sort("weighted_ipm", descending=True)
    elif ranking == "cd":
        out = out.sort("cd_score", descending=True)
    else:
        out = out.with_columns(
            pl.col("weighted_ipm")
            .rank(method="ordinal", descending=True)
            .cast(pl.Float64)
            .alias("new_freq_rank")
        ).with_columns(
            (
                pl.col("new_freq_rank") * (1 - cd_weight)
                + pl.col("cd_rank").cast(pl.Float64) * cd_weight
            ).alias("blend")
        ).sort("blend")

    return out.with_row_index("new_rank", offset=1)

def cognate_label(frame: pl.DataFrame) -> pl.DataFrame:
    """Add a compact "en de" style column naming the cognate languages.

    Five separate boolean columns would not fit in the explorer table, but
    the user asked for cognates in five specific languages, so the table
    shows which of them apply to each word.
    """
    parts = []
    for lang in COGNATE_LANGS:
        parts.append(
            pl.when(pl.col(f"cognate_{lang}"))
            .then(pl.lit(lang))
            .otherwise(pl.lit(""))
            .alias(f"_cog_{lang}")
        )
    frame = frame.with_columns(parts)
    # The languages are joined with a space, but a word that is a cognate
    # in only one language would pick up the empty placeholders' spaces
    # too -- so the result is normalised to single spaces.
    label = pl.concat_str(
        [pl.col(f"_cog_{lang}") for lang in COGNATE_LANGS], separator=" "
    ).alias("cognate")
    return frame.with_columns(
        label.str.replace_all(r"\s+", " ").str.strip_chars().alias("cognate")
    ).drop([f"_cog_{lang}" for lang in COGNATE_LANGS])
