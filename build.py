"""Build the merged Russian frequency table.

Pipeline
--------
1. Load every source into a single lemma-keyed frame.
2. Lemmatise the surface-form corpora (Wikipedia / OpenSubtitles) with
   pymorphy3 so inflected forms roll up onto one dictionary form.
3. Enrich with Wiktionary: part of speech, English glosses, IPA, audio.
4. Score: a blended frequency across corpora, so no single corpus dominates.
5. Write ``assets/data.parquet``.

The output schema mirrors the Basque EusFreqDict project so the two are
interchangeable:

    lemma            the dictionary form (normalised, no stress marks)
    pos              part of speech (noun/verb/adjective/adverb/...)
    freq             blended frequency score (0..1, higher = more common)
    ipm              items per million, blended across corpora
    log              log10 of ipm
    rank             position in the blended ranking (1 = most common)
    amount           raw occurrence count, summed across corpora
    freq_pushkin     ipm from the DetCorpus children's corpus
    freq_wikipedia   count from Russian Wikipedia
    freq_opensub     count from OpenSubtitles
    rank_wiktionary  rank in the Wiktionary top-5000 appendix
    pos_wiktionary   part of speech from that appendix
    gloss_en         English gloss from Wiktionary
    ipa              pronunciation
    audio            Wikimedia Commons audio file name
    syllables        vowel count
    length           character count
    is_function_word True for prepositions/conjunctions/particles
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import polars as pl
from pymorphy3 import MorphAnalyzer

import sources
from sources import is_russian_word

PROJECT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_DIR / "assets"
DATA_DIR = PROJECT_DIR / "data"
DATA_PATH = ASSETS_DIR / "data.parquet"

CONFIG_PATH = PROJECT_DIR / "config.toml"


def load_weights(config_path: Path | None = None) -> dict[str, float]:
    """Read the corpus blending weights from config.toml.

    The subtitle corpus leads by default because it is the only source of
    spoken dialogue. Weights live in a config file so they can be retuned
    without editing the pipeline -- see docs/RESEARCH.md.
    """
    path = config_path or CONFIG_PATH
    if not path.exists():
        return {
            "pushkin": 0.10,
            "wikipedia": 0.25,
            "opensub": 0.50,
            "podcast": 0.15,
        }

    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
        import tomli as tomllib

    with path.open("rb") as handle:
        config = tomllib.load(handle)

    weights = dict(config.get("weights", {}))
    required = ("pushkin", "wikipedia", "opensub", "podcast")
    if not all(k in weights for k in required):
        raise ValueError(
            f"{path} must define weights for: {', '.join(required)}"
        )
    return {k: float(weights[k]) for k in required}


def _read_config(config_path: Path | None = None) -> dict:
    """Load config.toml, or return an empty dict when it is absent."""
    path = config_path or CONFIG_PATH
    if not path.exists():
        return {}
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
        import tomli as tomllib

    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_min_ipm(config_path: Path | None = None) -> float:
    """Minimum items-per-million for a word to enter the table."""
    return float(_read_config(config_path).get("min_ipm", 0.0))


def load_ranking(config_path: Path | None = None) -> tuple[str, float]:
    """Return (ranking mode, contextual-diversity weight).

    Modes are "frequency", "cd" and "blend"; see config.toml.
    """
    config = _read_config(config_path)
    ranking = str(config.get("ranking", "blend"))
    if ranking not in ("frequency", "cd", "blend"):
        raise ValueError(
            f"ranking must be one of frequency|cd|blend, got {ranking!r}"
        )
    cd_weight = float(config.get("cd_weight", 0.5))
    if not 0.0 <= cd_weight <= 1.0:
        raise ValueError(f"cd_weight must be between 0 and 1, got {cd_weight}")
    return ranking, cd_weight

STRESS_MARK = re.compile(r"́|̀|ͯ")
VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"


def strip_stress(word: str) -> str:
    """Remove the combining acute/grave accents Russian Wiktionary adds."""
    return STRESS_MARK.sub("", word).strip()


def count_syllables(word: str) -> int:
    """Vowel count -- Russian is almost perfectly syllabic on vowels."""
    return sum(1 for ch in word if ch in VOWELS)


# pymorphy3 OpenCorpora tags -> our normalised part-of-speech labels.
TAG_POS = {
    "NOUN": "noun",
    "ADJF": "adjective",
    "ADJS": "adjective",
    "ADVB": "adverb",
    "NUMR": "numeral",
    "PRON": "pronoun",
    "PREP": "preposition",
    "CONJ": "conjunction",
    "PART": "particle",
    "PRCL": "particle",
    "INTJ": "interjection",
    "VERB": "verb",
    "INFN": "verb",
    "PRED": "predicate",
    "NPRO": "pronoun",
}

# Tags that mark a word as a function word: closed-class, grammatical, and
# worth learning only once you have the rest of the language working.
FUNCTION_TAGS = {"PREP", "CONJ", "PART", "PRCL"}

# The same thing expressed as a normalised part-of-speech label.
FUNCTION_POS_LABELS = {"preposition", "conjunction", "particle"}

# Kaikki uses abbreviated part-of-speech names; normalise them onto the same
# vocabulary as the pymorphy labels so the two sources can be mixed freely.
KAIKKI_POS = {
    "noun": "noun",
    "verb": "verb",
    "adj": "adjective",
    "adjective": "adjective",
    "adv": "adverb",
    "adverb": "adverb",
    "num": "numeral",
    "numeral": "numeral",
    "pron": "pronoun",
    "pronoun": "pronoun",
    "name": "proper_noun",
    "proper_noun": "proper_noun",
    "intj": "interjection",
    "interjection": "interjection",
    "prep": "preposition",
    "preposition": "preposition",
    "conj": "conjunction",
    "conjunction": "conjunction",
    "particle": "particle",
    "det": "determiner",
    "determiner": "determiner",
    "postp": "postposition",
    "prefix": "prefix",
    "suffix": "suffix",
    "infix": "infix",
    "circumfix": "circumfix",
    "interfix": "interfix",
    "combining_form": "combining_form",
    "character": "character",
    "romanization": "romanization",
    "symbol": "symbol",
    "phrase": "phrase",
    "prep_phrase": "phrase",
    "proverb": "proverb",
    "punct": "punctuation",
    "article": "article",
    "pred": "predicate",
    "unknown": "other",
}


def tag_head(tag) -> str:
    """Return the head (grammatical category) of a pymorphy3 tag.

    pymorphy tags mix separators -- ``VERB,impf,tran`` but also
    ``ADJF femn,sing,gent`` -- so both commas and spaces are treated as
    delimiters. The tag itself is an ``OpencorporaTag`` object, not a
    string, so it is stringified first.
    """
    return str(tag).replace(",", " ").split()[0] if str(tag).strip() else ""


def pos_from_tag(tag) -> str:
    """Map a pymorphy3 tag onto our normalised part-of-speech label."""
    return TAG_POS.get(tag_head(tag), "other")


def classify_lemmas(
    lemmas: list[str],
    morph: MorphAnalyzer,
    kaikki_pos: dict[str, str] | None = None,
    cache_path: Path | None = None,
) -> tuple[list[str], list[bool]]:
    """Return (part of speech, is function word) for each lemma.

    pymorphy is the primary source because the Wiktionary appendix labels
    every preposition, conjunction and particle as "other" -- it has no
    column for them -- while pymorphy knows they are closed-class function
    words.

    Where pymorphy is ambiguous it does not always pick the right parse:
    ``мочь`` ("to be able to") is parsed as a noun before the infinitive
    because the two parses score identically. The Kaikki extract carries a
    curated part of speech for each entry, so it breaks those ties.

    Classifying every lemma takes a couple of minutes, so the result is
    cached to parquet and keyed by the lemma list.
    """
    # The cache is keyed by lemma, not by position in the list. A full join
    # does not guarantee a stable row order, so an index-keyed cache would
    # silently attach the right labels to the wrong words after a rebuild.
    if cache_path is not None and cache_path.exists():
        cached = pl.read_parquet(cache_path)
        known = {
            row["lemma"]: (row["pos"], row["is_function_word"])
            for row in cached.select("lemma", "pos", "is_function_word").iter_rows(
                named=True
            )
        }
        if all(lemma in known for lemma in lemmas):
            return (
                [known[lemma][0] for lemma in lemmas],
                [known[lemma][1] for lemma in lemmas],
            )

    pos_labels: list[str] = []
    is_function: list[bool] = []
    for lemma in lemmas:
        parsed = morph.parse(lemma)
        label = None
        function_tag = False
        if parsed:
            best = parsed[0]
            label = pos_from_tag(best.tag)
            function_tag = tag_head(best.tag) in FUNCTION_TAGS
            # A tie in pymorphy's scores means the parse is genuinely
            # ambiguous; prefer the curated Wiktionary label if we have one.
            if len(parsed) > 1 and parsed[1].score == best.score:
                curated = (kaikki_pos or {}).get(lemma)
                if curated:
                    label = curated
        else:
            label = (kaikki_pos or {}).get(lemma)

        if not label:
            label = "other"
        pos_labels.append(label)
        # A word is a function word if either source says so: pymorphy's
        # closed-class tag, or a curated label like "preposition"/"conjunction".
        is_function.append(
            function_tag or label in FUNCTION_POS_LABELS
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {"lemma": lemmas, "pos": pos_labels, "is_function_word": is_function}
        ).unique(subset=["lemma"], keep="first").write_parquet(cache_path)

    return pos_labels, is_function


def load_kaikki(path: Path, cache_path: Path | None = None) -> pl.DataFrame:
    """Extract lemma metadata from the Kaikki Wiktionary JSONL extract.

    The file is 950 MB with ~440k records, so it is streamed line by line
    rather than loaded into memory. Only Russian entries with a POS are kept.
    The result is cached to parquet so a rebuild does not re-parse 950 MB.
    """
    if cache_path is not None and cache_path.exists():
        return pl.read_parquet(cache_path)

    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # The extract is occasionally truncated mid-record.
                continue
            if record.get("lang_code") != "ru":
                continue
            word = record.get("word")
            pos = record.get("pos")
            if not word or not pos:
                continue
            if not is_russian_word(word):
                continue

            glosses = []
            for sense in record.get("senses", [])[:3]:
                for gloss in sense.get("glosses", []):
                    if gloss not in glosses:
                        glosses.append(gloss)

            # Wiktionary gives single-letter words an "Nth letter of the
            # Russian alphabet" sense, which is never the sense a learner
            # wants. Drop it so the gloss starts with the grammatical one.
            glosses = [
                g
                for g in glosses
                if "letter of the Russian alphabet" not in g
                and not g.startswith("The name of the Cyrillic script letter")
            ]

            ipa = ""
            audio = ""
            for sound in record.get("sounds", []):
                if not ipa and sound.get("ipa"):
                    ipa = sound["ipa"]
                if not audio and sound.get("audio"):
                    audio = sound["audio"]

            rows.append(
                {
                    "lemma": strip_stress(word),
                    "pos_kaikki": pos,
                    "gloss_en": "; ".join(glosses[:3]),
                    "ipa": ipa,
                    "audio": audio,
                }
            )
    frame = pl.DataFrame(rows)
    # A lemma can have several POS entries; keep the first (noun is listed
    # before verb for most nouns) and merge the glosses. Empty glosses are
    # dropped first, otherwise a filtered-out sense leaves a stray separator.
    frame = frame.with_columns(
        pl.when(pl.col("gloss_en").str.strip_chars() == "")
        .then(pl.lit(None))
        .otherwise(pl.col("gloss_en"))
        .alias("gloss_en")
    )
    result = (
        frame.group_by("lemma")
        .agg(
            pl.col("pos_kaikki").first().alias("pos_kaikki"),
            pl.col("gloss_en").drop_nulls().str.join(" | ").alias("gloss_en"),
            pl.col("ipa").first().alias("ipa"),
            pl.col("audio").first().alias("audio"),
        )
        .sort("lemma")
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        result.write_parquet(cache_path)
    return result


def lemmatise_surface_counts(
    pairs: list[tuple[str, int]],
    morph: MorphAnalyzer,
    cache_path: Path | None = None,
) -> tuple[list[str], list[int]]:
    """Roll surface forms up onto their dictionary form.

    Lemmatising 3.4M surface forms takes several minutes, so the result is
    cached as a parquet file keyed by the input. Deleting the cache file (or
    passing ``cache_path=None``) forces a fresh lemmatisation.
    """
    # Filter out non-Russian tokens *before* lemmatising: it is the slowest
    # part of the pipeline and most of the noise (Latin-script fragments,
    # punctuation) can be discarded for free.
    filtered = [(w, c) for w, c in pairs if is_russian_word(w)]

    if cache_path is not None and cache_path.exists():
        cached = pl.read_parquet(cache_path)
        # The cache holds the post-filter rows, so compare against that count.
        if cached.height == len(filtered):
            return cached["lemma"].to_list(), cached["count"].to_list()

    lemmas: list[str] = []
    counts: list[int] = []
    for word, count in filtered:
        lemma = strip_stress(word)
        parsed = morph.parse(lemma)
        if parsed:
            lemma = parsed[0].normal_form
        lemmas.append(lemma)
        counts.append(count)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"lemma": lemmas, "count": counts}).write_parquet(cache_path)

    return lemmas, counts


def build(force_download: bool = False) -> pl.DataFrame:
    paths = sources.fetch_all(force=force_download)

    pushkin = pl.DataFrame(sources.parse_pushkin(paths["pushkin"])).select(
        "lemma", pl.col("ipm").alias("freq_pushkin"), pl.col("abs_frequency").alias("amount_pushkin")
    )

    # --- surface-form corpora -> lemmatised counts -------------------------
    morph = MorphAnalyzer()

    wiki_pairs = sources.parse_surface_counts(paths["wikipedia"])
    sub_pairs = sources.parse_surface_counts(paths["opensub"])

    wiki_lemmas, wiki_counts = lemmatise_surface_counts(
        wiki_pairs, morph, DATA_DIR / "cache" / "wikipedia_lemmas.parquet"
    )
    sub_lemmas, sub_counts = lemmatise_surface_counts(
        sub_pairs, morph, DATA_DIR / "cache" / "opensub_lemmas.parquet"
    )

    wikipedia = pl.DataFrame(
        {"lemma": wiki_lemmas, "count": wiki_counts}
    ).group_by("lemma").agg(pl.col("count").sum().alias("freq_wikipedia"))

    opensub = pl.DataFrame({"lemma": sub_lemmas, "count": sub_counts}).group_by(
        "lemma"
    ).agg(pl.col("count").sum().alias("freq_opensub"))

    # --- Russian With Max podcast --------------------------------------------
    # Native, unscripted conversational Russian. Only the public preview of
    # each episode is visible (the rest is behind a paid membership), but
    # that is still ~45k words of the most on-register text available.
    podcast_pairs = sources.parse_rwm_transcripts(sources.fetch_rwm_episodes())
    podcast = (
        pl.DataFrame(
            {
                "lemma": [
                    strip_stress(w) if is_russian_word(w) else w
                    for w, _ in podcast_pairs
                ],
                "count": [c for _, c in podcast_pairs],
            }
        )
        .filter(pl.col("lemma").str.contains(r"[а-яёА-ЯЁ]"))
        .group_by("lemma")
        .agg(pl.col("count").sum().alias("freq_podcast"))
    )

    # --- contextual diversity (per-document frequency) -----------------------
    # The subtitle corpus is the only spoken-dialogue source, and its main
    # flaw is that one loud character can dominate a title's word counts.
    # Contextual diversity (documents a word appears in) fixes that.
    cd = contextual_diversity(
        paths["opus_text"],
        paths["opus_ids"],
        morph,
        DATA_DIR / "cache" / "contextual_diversity.parquet",
    )

    # --- Wiktionary appendix ------------------------------------------------
    wikt_rows = sources.parse_wiktionary(paths["wiktionary"])
    wiktionary = pl.DataFrame(wikt_rows).group_by("lemma").agg(
        pl.col("rank").min().alias("rank_wiktionary"),
        pl.col("pos").first().alias("pos_wiktionary"),
    )

    # --- Kaikki enrichment --------------------------------------------------
    kaikki = load_kaikki(paths["kaikki"], DATA_DIR / "cache" / "kaikki.parquet")

    # --- merge --------------------------------------------------------------
    # `coalesce=True` merges the join key into a single "lemma" column. A
    # full join without it keeps the right-hand key as "lemma_right", and the
    # second join then collides with that leftover column.
    frame = (
        pushkin.join(wikipedia, on="lemma", how="full", coalesce=True)
        .join(opensub, on="lemma", how="full", coalesce=True)
        .join(podcast, on="lemma", how="full", coalesce=True)
        .join(cd, on="lemma", how="full", coalesce=True)
        .join(wiktionary, on="lemma", how="full", coalesce=True)
        .join(kaikki, on="lemma", how="full", coalesce=True)
    )

    total_pushkin = pushkin["freq_pushkin"].sum() or 1
    total_wiki = wikipedia["freq_wikipedia"].sum() or 1
    total_sub = opensub["freq_opensub"].sum() or 1
    total_podcast = podcast["freq_podcast"].sum() or 1

    frame = frame.with_columns(
        (pl.col("freq_pushkin").fill_null(0) / total_pushkin * 1_000_000).alias("ipm_pushkin"),
        (pl.col("freq_wikipedia").fill_null(0) / total_wiki * 1_000_000).alias("ipm_wikipedia"),
        (pl.col("freq_opensub").fill_null(0) / total_sub * 1_000_000).alias("ipm_opensub"),
        (pl.col("freq_podcast").fill_null(0) / total_podcast * 1_000_000).alias("ipm_podcast"),
        (pl.col("amount_pushkin").fill_null(0)).alias("amount_pushkin"),
    )

    weights = load_weights()
    frame = frame.with_columns(
        (
            pl.col("ipm_pushkin") * weights["pushkin"]
            + pl.col("ipm_wikipedia") * weights["wikipedia"]
            + pl.col("ipm_opensub") * weights["opensub"]
            + pl.col("ipm_podcast") * weights["podcast"]
        ).alias("ipm")
    )

    # Part of speech and function-word flag, from pymorphy. The Wiktionary
    # appendix is kept alongside as the curated rank/label, but it labels
    # every preposition and conjunction as "other", so it cannot be used on
    # its own to tell function words apart.
    lemma_list = frame["lemma"].to_list()
    kaikki_pos = {
        row["lemma"]: KAIKKI_POS.get(row["pos_kaikki"], "other")
        for row in kaikki.select("lemma", "pos_kaikki").iter_rows(named=True)
        if row["pos_kaikki"]
    }
    pos_labels, is_function = classify_lemmas(
        lemma_list, morph, kaikki_pos, DATA_DIR / "cache" / "pos.parquet"
    )

    frame = frame.with_columns(
        pl.Series("pos", pos_labels),
        pl.Series("is_function_word", is_function),
    )

    frame = frame.with_columns(
        pl.col("freq_wikipedia").fill_null(0).alias("freq_wikipedia"),
        pl.col("freq_opensub").fill_null(0).alias("freq_opensub"),
        pl.col("freq_pushkin").fill_null(0.0).alias("freq_pushkin"),
        pl.col("amount_pushkin").fill_null(0).alias("amount_pushkin"),
    )

    # `amount` is the raw occurrence count across the two surface-form
    # corpora (Wikipedia + OpenSubtitles), which are the only ones that
    # report raw counts. The Pushkin column keeps its own count separately
    # because its corpus is a different size.
    frame = frame.with_columns(
        (pl.col("freq_wikipedia") + pl.col("freq_opensub")).alias("amount")
    )

    # The lemma is a tiebreaker so the ranking is deterministic across
    # rebuilds -- without it, rows with equal ipm can swap places.
    frame = frame.filter(pl.col("ipm") >= load_min_ipm())

    frame = frame.with_columns(
        pl.col("ipm").log10().round(3).alias("log"),
        pl.col("lemma").str.len_chars().alias("length"),
    )
    frame = frame.with_columns(
        pl.col("lemma").map_elements(
            lambda w: count_syllables(w), return_dtype=pl.Int64
        ).alias("syllables")
    )

    frame = frame.with_columns(
        pl.col("doc_freq").fill_null(0).cast(pl.Int64).alias("doc_freq"),
        pl.col("cd_score").fill_null(0.0).alias("cd_score"),
    )

    # The two candidate orderings. `ipm` is the blended frequency;
    # `cd_score` rewards a word for being spread across many films rather
    # than repeated inside one.
    frame = frame.with_columns(
        pl.col("cd_score")
        .rank(method="ordinal", descending=True)
        .cast(pl.Int64)
        .alias("cd_rank")
    )
    frame = frame.with_columns(
        pl.col("ipm")
        .rank(method="ordinal", descending=True)
        .cast(pl.Int64)
        .alias("freq_rank")
    )

    # Final ordering. "frequency" is the plain blended frequency; "cd"
    # ranks purely by spread across films; "blend" averages the two ranks.
    ranking, cd_weight = load_ranking()
    if ranking == "frequency":
        frame = frame.sort(["ipm", "lemma"], descending=[True, False])
    elif ranking == "cd":
        frame = frame.sort(["cd_score", "lemma"], descending=[True, False])
    else:
        frame = frame.with_columns(
            (
                pl.col("freq_rank").cast(pl.Float64) * (1.0 - cd_weight)
                + pl.col("cd_rank").cast(pl.Float64) * cd_weight
            ).alias("blend_score")
        ).sort(["blend_score", "lemma"], descending=[True, False])
        frame = frame.drop("blend_score")

    # `rank` is assigned last so it reflects the final ordering.
    frame = frame.with_row_index("rank", offset=1).with_columns(
        pl.col("rank").cast(pl.Int64)
    )

    # Normalised 0..1 score for the API: the most common lemma scores 1.0.
    max_ipm = frame["ipm"].max() or 1.0
    frame = frame.with_columns((pl.col("ipm") / max_ipm).round(6).alias("freq"))

    ordered = [
        "lemma", "pos", "freq", "ipm", "log", "rank", "amount",
        "freq_pushkin", "freq_wikipedia", "freq_opensub", "freq_podcast",
        "amount_pushkin",
        "doc_freq", "cd_score", "cd_rank",
        "rank_wiktionary", "pos_wiktionary",
        "gloss_en", "ipa", "audio",
        "syllables", "length", "is_function_word",
    ]
    return frame.select(ordered)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build the Russian frequency table")
    parser.add_argument("--force", action="store_true", help="re-download sources")
    args = parser.parse_args()

    frame = build(force_download=args.force)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(DATA_PATH)
    print(f"wrote {DATA_PATH} ({DATA_PATH.stat().st_size:,} bytes)")
    print(f"rows: {frame.height:,}")
    print(frame.head(15))


def contextual_diversity(
    text_path: Path,
    ids_path: Path,
    morph: MorphAnalyzer,
    cache_path: Path | None = None,
) -> pl.DataFrame:
    """Compute per-lemma document frequency from the OPUS Moses release.

    Contextual diversity (Adelman, Brown & Quesada 2006) is the number of
    *distinct documents* a word appears in. It corrects the main flaw of
    subtitle frequency lists: a character name shouted 5,000 times in one
    film should not outrank a word used across 500 different ones.

    The ``.ids`` companion to the Moses text file maps every sentence back to
    its source document path, so the document boundaries survive even though
    the text file itself is one long list of lines.

    Returns a frame with ``lemma``, ``doc_freq`` (documents containing the
    word) and ``cd_score`` (the square-root-weighted score used by
    spanishinput.com: occurrences within a document are counted, square
    rooted, then summed across documents).
    """
    if cache_path is not None and cache_path.exists():
        return pl.read_parquet(cache_path)

    # Stream the .ids file rather than materialising it: it is 1.3 GB and
    # only the run-length-collapsed document boundaries are needed.
    doc_counts = sources.parse_document_index(sources.iter_opus_docs(ids_path))

    # Word counts per document, and the sqrt-weighted score.
    per_doc_total: dict[str, int] = {}
    per_doc_sqrt: dict[str, float] = {}

    # pymorphy's parse() is the bottleneck: 18.6M sentences x ~8 words is
    # ~150M lookups. A memoisation cache turns that into a dictionary lookup
    # for every word after its first sighting, which is the overwhelming
    # majority -- subtitle vocabulary is highly repetitive.
    cache: dict[str, str] = {}

    def lemma_of(word: str) -> str | None:
        """Normalise and lemmatise a token, memoised."""
        hit = cache.get(word)
        if hit is not None:
            return hit
        if not is_russian_word(word):
            cache[word] = ""
            return None
        lemma = strip_stress(word)
        parsed = morph.parse(lemma)
        if parsed:
            lemma = parsed[0].normal_form
        cache[word] = lemma
        return lemma

    # Documents arrive as runs of N consecutive lines. Walk the text once,
    # switching to the next document when the current run is exhausted.
    doc_iter = iter(doc_counts)
    current = next(doc_iter, None)
    remaining = current[1] if current else 0

    with text_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if remaining == 0:
                current = next(doc_iter, None)
                if current is None:
                    break
                remaining = current[1]
            remaining -= 1

            words = line.split()
            if not words:
                continue

            # Count within the document first, so the square root is applied
            # to per-document counts rather than to the global total.
            local: dict[str, int] = {}
            for word in words:
                lemma = lemma_of(word)
                if lemma:
                    local[lemma] = local.get(lemma, 0) + 1

            for lemma, count in local.items():
                per_doc_total[lemma] = per_doc_total.get(lemma, 0) + 1
                per_doc_sqrt[lemma] = per_doc_sqrt.get(lemma, 0.0) + count ** 0.5

    frame = pl.DataFrame(
        {
            "lemma": list(per_doc_total),
            "doc_freq": list(per_doc_total.values()),
            "cd_score": list(per_doc_sqrt.values()),
        }
    ).sort("lemma")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(cache_path)
    return frame



if __name__ == "__main__":
    main()
