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
import os
import time
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
from pymorphy3 import MorphAnalyzer

import enrich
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



def _classify_chunk(args) -> list[tuple[str, str, bool]]:
    """Classify a chunk of lemmas. Runs in a worker process."""
    lemmas, kaikki_pos = args
    morph = MorphAnalyzer()
    out = []
    for lemma in lemmas:
        parsed = morph.parse(lemma)
        label = None
        function_tag = False
        if parsed:
            best = parsed[0]
            label = pos_from_tag(best.tag)
            function_tag = tag_head(best.tag) in FUNCTION_TAGS
            if len(parsed) > 1 and parsed[1].score == best.score:
                curated = kaikki_pos.get(lemma)
                if curated:
                    label = curated
        else:
            label = kaikki_pos.get(lemma)
        if not label:
            label = "other"
        out.append((lemma, label, function_tag or label in FUNCTION_POS_LABELS))
    return out


def classify_missing(
    lemmas: list[str], kaikki_pos: dict[str, str], workers: int | None = None
) -> pl.DataFrame:
    """Classify the lemmas that are missing from the cache.

    pymorphy is CPU-bound, so the work is split across threads.

    Returns a polars frame rather than a dict: a 3.4M-entry dict of dicts
    is over a gigabyte of Python objects, which is enough to get the build
    OOM-killed on an 8 GB machine.
    """
    if not lemmas:
        return pl.DataFrame(
            {"lemma": [], "pos": [], "is_function_word": []},
            schema={"lemma": pl.String, "pos": pl.String, "is_function_word": pl.Boolean},
        )

    workers = workers or max(1, (os.cpu_count() or 2))
    if workers == 1 or len(lemmas) < 50_000:
        rows = _classify_chunk((lemmas, kaikki_pos))
        return pl.DataFrame(
            {
                "lemma": [r[0] for r in rows],
                "pos": [r[1] for r in rows],
                "is_function_word": [r[2] for r in rows],
            },
            schema={"lemma": pl.String, "pos": pl.String, "is_function_word": pl.Boolean},
        )

    # Threads rather than processes: each pymorphy worker would need its own
    # ~50 MB OpenCorpora dictionary, and the build already holds ~2.9 GB,
    # so a process pool gets OOM-killed. The GIL is released inside
    # pymorphy's parse, so threads still give real parallelism here.
    size = (len(lemmas) + workers - 1) // workers
    chunks = [
        (lemmas[i : i + size], kaikki_pos) for i in range(0, len(lemmas), size)
    ]

    frames = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_classify_chunk, chunks):
            frames.append(
                pl.DataFrame(
                    {
                        "lemma": [r[0] for r in result],
                        "pos": [r[1] for r in result],
                        "is_function_word": [r[2] for r in result],
                    },
                    schema={
                        "lemma": pl.String,
                        "pos": pl.String,
                        "is_function_word": pl.Boolean,
                    },
                )
            )
    return pl.concat(frames) if frames else pl.DataFrame()

def classify_lemmas(
    lemmas: list[str],
    morph: MorphAnalyzer,
    kaikki_pos: dict[str, str] | None = None,
    cache_path: Path | None = None,
) -> pl.DataFrame:
    """Return a frame of ``lemma``, ``pos`` and ``is_function_word``.

    pymorphy is the primary source because the Wiktionary appendix labels
    every preposition, conjunction and particle as "other" -- it has no
    column for them -- while pymorphy knows they are closed-class function
    words.

    Where pymorphy is ambiguous it does not always pick the right parse:
    ``мочь`` ("to be able to") is parsed as a noun before the infinitive
    because the two parses score identically. The Kaikki extract carries a
    curated part of speech for each entry, so it breaks those ties.

    The result is cached to parquet, keyed by lemma. The cache is used
    incrementally: a lemma that is already known is not re-parsed, so
    adding a new source only costs the new words.

    Everything is held as a polars frame rather than a Python dict -- a
    3.4M-entry dict of dicts is over a gigabyte of Python objects and gets
    the build OOM-killed on an 8 GB machine.
    """
    schema = {
        "lemma": pl.String,
        "pos": pl.String,
        "is_function_word": pl.Boolean,
    }

    known = pl.DataFrame(schema=schema)
    if cache_path is not None and cache_path.exists():
        known = pl.read_parquet(cache_path)

    # Only the lemmas that are not already cached need classifying.
    requested = pl.DataFrame({"lemma": lemmas}, schema={"lemma": pl.String})
    todo_frame = requested.join(
        known.select("lemma"), on="lemma", how="anti"
    )
    todo = todo_frame.get_column("lemma").to_list()

    if todo:
        classified = classify_missing(todo, kaikki_pos or {})
        known = pl.concat([known, classified], how="vertical_relaxed")
        known = known.unique(subset=["lemma"], keep="first")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            known.write_parquet(cache_path)

    return known.select("lemma", "pos", "is_function_word")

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


# pymorphy gives these nouns an old-fashioned "-ие" dictionary form, but people
# write "-ье": subtitles have счастье 14,811 times and счастие 44 times.
# Reviewed by hand. Words used in both spellings, such as проклятие, are left
# out. "воскресение" (resurrection) is counted with "воскресенье" (Sunday),
# which is far more common; the sources are too mixed to separate them.
SPELLINGS = {
    "счастие": "счастье",
    "воскресение": "воскресенье",
    "печение": "печенье",
    "веселие": "веселье",
    "несчастие": "несчастье",
    "ожерелие": "ожерелье",
    "ущелие": "ущелье",
    "похмелие": "похмелье",
    "варение": "варенье",
    "питие": "питьё",
    "предгорие": "предгорье",
}


def correct_spellings(frame: pl.DataFrame) -> pl.DataFrame:
    """Use the everyday spelling, adding up rows that become the same word."""
    return (
        frame.with_columns(pl.col("lemma").replace(SPELLINGS))
        .group_by("lemma", maintain_order=True)
        .agg(pl.all().sum())
    )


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

    # The cache maps the source word to its lemma, so it survives a change
    # in the corpus list and only new words need lemmatising.
    known: dict[str, str] = {}
    if cache_path is not None and cache_path.exists():
        cached = pl.read_parquet(cache_path)
        known = dict(
            zip(cached["word"].to_list(), cached["lemma"].to_list())
        )

    lemmas: list[str] = []
    counts: list[int] = []
    for word, count in filtered:
        lemma = known.get(word)
        if lemma is None:
            candidate = strip_stress(word)
            parsed = morph.parse(candidate)
            lemma = parsed[0].normal_form if parsed else candidate
            known[word] = lemma
        lemmas.append(SPELLINGS.get(lemma, lemma))
        counts.append(count)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {
                "word": list(known),
                "lemma": list(known.values()),
            }
        ).write_parquet(cache_path)

    return lemmas, counts


def _log(message: str) -> None:
    """Print a timestamped progress line.

    The build takes long enough that it is worth showing where the time
    goes, especially when a session timeout cuts it short.
    """
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# The columns of the finished table, in order.
COLUMNS = [
    "lemma", "pos", "freq", "ipm", "log", "rank", "amount",
    "freq_pushkin", "freq_wikipedia", "freq_opensub", "freq_podcast",
    "ipm_pushkin", "ipm_wikipedia", "ipm_opensub", "ipm_podcast",
    "amount_pushkin",
    "doc_freq", "cd_score", "cd_rank",
    "rank_wiktionary", "pos_wiktionary",
    "gloss_en", "ipa", "audio",
    "syllables", "length", "is_function_word",
    "is_cognate",
    "cognate_en", "cognate_es", "cognate_fr", "cognate_de", "cognate_it",
    "in_anki",
    "known",
]


def blend(frame: pl.DataFrame) -> pl.DataFrame:
    """Set ``ipm``, the weighted sum of the per-corpus rates."""
    weights = load_weights()
    return frame.with_columns(
        (
            pl.col("ipm_pushkin") * weights["pushkin"]
            + pl.col("ipm_wikipedia") * weights["wikipedia"]
            + pl.col("ipm_opensub") * weights["opensub"]
            + pl.col("ipm_podcast") * weights["podcast"]
        ).alias("ipm")
    )


def rank_words(frame: pl.DataFrame) -> pl.DataFrame:
    """Order the table by the configured ranking and set the rank columns."""
    # `ipm` is the blended frequency; `cd_score` rewards a word for being
    # spread across many films rather than repeated inside one.
    frame = frame.with_columns(
        pl.col("cd_score").rank(method="ordinal", descending=True)
        .cast(pl.Int64).alias("cd_rank"),
        pl.col("ipm").rank(method="ordinal", descending=True)
        .cast(pl.Int64).alias("freq_rank"),
    )

    # "frequency" is the plain blended frequency; "cd" ranks purely by spread
    # across films; "blend" averages the two ranks.
    ranking, cd_weight = load_ranking()
    if ranking == "frequency":
        frame = frame.sort(["ipm", "lemma"], descending=[True, False])
    elif ranking == "cd":
        frame = frame.sort(["cd_score", "lemma"], descending=[True, False])
    else:
        # Both rank columns are "1 = best", so the blended rank is also
        # "1 = best" and must be sorted ascending.
        frame = frame.with_columns(
            (
                pl.col("freq_rank").cast(pl.Float64) * (1.0 - cd_weight)
                + pl.col("cd_rank").cast(pl.Float64) * cd_weight
            ).alias("blend_score")
        ).sort(["blend_score", "lemma"], descending=[False, False])
        frame = frame.drop("blend_score")

    # Normalised 0..1 score for the API: the most common lemma scores 1.0.
    max_ipm = frame["ipm"].max() or 1.0
    return (
        frame.drop("freq_rank")
        .with_row_index("rank", offset=1)
        .with_columns(
            pl.col("rank").cast(pl.Int64),
            (pl.col("ipm") / max_ipm).round(6).alias("freq"),
        )
    )


def build(force_download: bool = False) -> pl.DataFrame:
    started = time.time()
    paths = sources.fetch_all(force=force_download)
    _log(f"sources ready ({time.time() - started:.0f}s)")

    pushkin = pl.DataFrame(sources.parse_pushkin(paths["pushkin"])).select(
        "lemma", pl.col("ipm").alias("freq_pushkin"), pl.col("abs_frequency").alias("amount_pushkin")
    )
    pushkin = correct_spellings(pushkin)

    # --- surface-form corpora -> lemmatised counts -------------------------
    morph = MorphAnalyzer()

    wiki_pairs = sources.parse_surface_counts(paths["wikipedia"])
    sub_pairs = sources.parse_surface_counts(paths["opensub"])
    _log(f"surface counts parsed ({time.time() - started:.0f}s)")

    wiki_lemmas, wiki_counts = lemmatise_surface_counts(
        wiki_pairs, morph, DATA_DIR / "cache" / "wikipedia_lemmas.parquet"
    )
    sub_lemmas, sub_counts = lemmatise_surface_counts(
        sub_pairs, morph, DATA_DIR / "cache" / "opensub_lemmas.parquet"
    )
    _log(f"surface forms lemmatised ({time.time() - started:.0f}s)")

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
    _log("fetching podcast episodes")
    podcast_pairs = sources.parse_rwm_transcripts(sources.fetch_rwm_episodes())
    _log(f"podcast fetched ({time.time() - started:.0f}s)")
    podcast_lemmas, podcast_counts = lemmatise_surface_counts(podcast_pairs, morph)
    podcast = pl.DataFrame(
        {"lemma": podcast_lemmas, "count": podcast_counts}
    ).group_by("lemma").agg(pl.col("count").sum().alias("freq_podcast"))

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
    cd = correct_spellings(cd)
    _log(f"contextual diversity ready ({time.time() - started:.0f}s)")

    # --- Wiktionary appendix ------------------------------------------------
    wikt_rows = sources.parse_wiktionary(paths["wiktionary"])
    wiktionary = pl.DataFrame(wikt_rows).group_by("lemma").agg(
        pl.col("rank").min().alias("rank_wiktionary"),
        pl.col("pos").first().alias("pos_wiktionary"),
    )

    # --- Kaikki enrichment --------------------------------------------------
    kaikki = load_kaikki(paths["kaikki"], DATA_DIR / "cache" / "kaikki.parquet")

    # The part of speech is classified before the merge. Classifying after
    # means the merged frame (hundreds of MB) is resident at the same time
    # as the classification working set, and the build gets OOM-killed on an
    # 8 GB machine. Doing it first keeps only the small frames alive.
    # Only lemmas that actually occur in a frequency corpus need classifying.
    # The union of every source is 3.4M lemmas, but two thirds of them have
    # no count anywhere -- they come from the Wiktionary and Kaikki lexical
    # tables, which list every word in the language. Classifying only the
    # ~1.4M that survive into the table cuts the slowest step of the build
    # by more than half.
    lemma_list = (
        pushkin.select("lemma")
        .join(wikipedia.select("lemma"), on="lemma", how="full", coalesce=True)
        .join(opensub.select("lemma"), on="lemma", how="full", coalesce=True)
        .join(podcast.select("lemma"), on="lemma", how="full", coalesce=True)
        .join(cd.select("lemma"), on="lemma", how="full", coalesce=True)
        .select("lemma")
        .unique()
        .get_column("lemma")
        .to_list()
    )
    kaikki_pos = {
        row["lemma"]: KAIKKI_POS.get(row["pos_kaikki"], "other")
        for row in kaikki.select("lemma", "pos_kaikki").iter_rows(named=True)
        if row["pos_kaikki"]
    }
    _log(f"classifying part of speech for {len(lemma_list):,} lemmas "
         f"({time.time() - started:.0f}s)")
    pos_frame = classify_lemmas(
        lemma_list, morph, kaikki_pos, DATA_DIR / "cache" / "pos.parquet"
    )
    _log(f"part of speech done ({time.time() - started:.0f}s)")
    del lemma_list
    del kaikki_pos

    # --- etymological enrichment --------------------------------------------
    # Cognates, roots, derivations, related words and example sentences,
    # pulled from the Wiktionary etymology templates.
    _log("enriching with etymologies")
    enrichment = enrich.build_enrichment(
        paths["kaikki"],
        set(pos_frame.get_column("lemma").to_list()),
        DATA_DIR / "cache" / "enrichment.parquet",
    )
    _log(f"enrichment ready ({time.time() - started:.0f}s)")

    # Side tables for the morphology tab: suffix/prefix/root families and
    # the inverted base -> derived relation.
    enrich.build_side_tables(enrichment, DATA_DIR / "cache")
    _log(f"families built ({time.time() - started:.0f}s)")

    # The enrichment itself is written to its own asset file. It holds the
    # list-valued columns -- cognates, examples, related words -- which
    # would otherwise bloat the main table by ~50 MB per million rows.
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    enrichment.write_parquet(ASSETS_DIR / "enrichment.parquet")

    _log("merging")
    # --- merge --------------------------------------------------------------
    # `coalesce=True` merges the join key into a single "lemma" column. A
    # full join without it keeps the right-hand key as "lemma_right", and the
    # second join then collides with that leftover column.
    #
    # The per-corpus rates are computed *before* the join rather than after.
    # Each corpus has a different size, so a rate is only meaningful
    # relative to its own total -- and computing them on the source frames
    # first means the merge does not have to carry the extra columns
    # through six joins on a 1.4M-row table. That was enough to tip the
    # build into the OOM killer on an 8 GB machine.
    # The corpus totals are captured *before* the merge. The totals have to
    # come from the source frames rather than the merged one: a word that
    # appears in the subtitles but not on Wikipedia contributes to the
    # subtitle total, and the merged frame cannot distinguish that from a
    # word that is in neither.
    #
    # `freq_pushkin` is already a rate (the DetCorpus list publishes an
    # ipm column), so it is not divided again -- the other three are raw
    # counts and are turned into rates here.
    total_pushkin = pushkin["freq_pushkin"].sum() or 1
    total_wiki = wikipedia["freq_wikipedia"].sum() or 1
    total_sub = opensub["freq_opensub"].sum() or 1
    total_podcast = podcast["freq_podcast"].sum() or 1

    frame = (
        pushkin.join(wikipedia, on="lemma", how="full", coalesce=True)
        .join(opensub, on="lemma", how="full", coalesce=True)
        .join(podcast, on="lemma", how="full", coalesce=True)
        .join(cd, on="lemma", how="full", coalesce=True)
        .join(wiktionary, on="lemma", how="full", coalesce=True)
        .join(kaikki, on="lemma", how="full", coalesce=True)
    )

    # The sources are no longer needed; holding them costs a few hundred
    # megabytes that the rest of the build needs.
    del pushkin, wikipedia, opensub, podcast, cd, wiktionary, kaikki

    # The fills and the rate calculations have to be in *separate*
    # `with_columns` calls. Polars evaluates every expression in a single
    # call against the frame as it was before the call, so computing the
    # rates in the same call as the fills would divide the still-null
    # values -- leaving every rate null, and dropping all but 1,634 rows
    # at the `ipm > 0` filter further down.
    frame = frame.with_columns(
        pl.col("freq_wikipedia").fill_null(0).alias("freq_wikipedia"),
        pl.col("freq_opensub").fill_null(0).alias("freq_opensub"),
        pl.col("freq_pushkin").fill_null(0.0).alias("freq_pushkin"),
        # The podcast corpus is tiny -- it covers about 7,800 words, so
        # almost every row is missing from it. A null here would poison
        # any weighted sum that includes it.
        pl.col("freq_podcast").fill_null(0).alias("freq_podcast"),
        pl.col("amount_pushkin").fill_null(0).alias("amount_pushkin"),
    )

    # The per-corpus rates. The dashboard weights these rather than the
    # raw counts, because the corpora are wildly different sizes -- the
    # podcast transcript has a few thousand tokens against OpenSubtitles'
    # hundreds of millions.
    frame = frame.with_columns(
        (pl.col("freq_wikipedia") / total_wiki * 1_000_000).alias("ipm_wikipedia"),
        (pl.col("freq_opensub") / total_sub * 1_000_000).alias("ipm_opensub"),
        (pl.col("freq_podcast") / total_podcast * 1_000_000).alias("ipm_podcast"),
        # The Pushkin list already publishes a rate, but it is
        # renormalised here so that the four corpora are on one scale --
        # the sum of the per-word rates is 1,000,000 by construction.
        (pl.col("freq_pushkin") / total_pushkin * 1_000_000).alias("ipm_pushkin"),
    )

    _log(f"merged ({time.time() - started:.0f}s)")
    frame = blend(frame)

    # Attach the part of speech and function-word flag classified earlier.
    frame = frame.join(pos_frame, on="lemma", how="left", coalesce=True).with_columns(
        pl.col("pos").fill_null("other"),
        pl.col("is_function_word").fill_null(False),
    )

    # The etymological enrichment is kept in its own table rather than
    # joined onto the full 1.4M rows. The list-valued columns (cognates,
    # examples, related words) add ~50 MB per million rows, which was
    # enough to push the build into the OOM killer on an 8 GB machine --
    # and the enrichment only covers the top slice anyway.
    #
    # The two flat flags are copied onto the main table so that filtering
    # the browse slice by cognate does not need a join.
    enrichment_flags = enrichment.select(
        "lemma",
        "is_cognate",
        "cognate_en", "cognate_es", "cognate_fr", "cognate_de", "cognate_it",
    )
    frame = frame.join(
        enrichment_flags, on="lemma", how="left", coalesce=True
    ).with_columns(
        pl.col("is_cognate").fill_null(False),
        pl.col("cognate_en").fill_null(False),
        pl.col("cognate_es").fill_null(False),
        pl.col("cognate_fr").fill_null(False),
        pl.col("cognate_de").fill_null(False),
        pl.col("cognate_it").fill_null(False),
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
    # Rows with no occurrence anywhere are lexical entries pulled in from
    # Wiktionary, not frequency data. Drop them.
    frame = frame.filter(pl.col("ipm") > 0)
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

    # The Anki flag is populated by a later hookup that reads the user's
    # Anki collection; until then every word is unmarked.
    frame = frame.with_columns(pl.lit(False).alias("in_anki"))

    # The "known" flag is the user's own progress, toggled in the dashboard.
    # It lives in its own SQLite store (see dashboard/known.py), so the
    # column here is only the default: every word starts as not known.
    frame = frame.with_columns(pl.lit(False).alias("known"))

    frame = rank_words(frame)

    return frame.select(COLUMNS)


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

    # Counts are accumulated across all the sentences of one document, then
    # flushed once when the document ends. Flushing per sentence would
    # count sentences, not documents, and the "document frequency" would be
    # off by three orders of magnitude.
    doc_counts_local: dict[str, int] = {}

    def flush_document() -> None:
        """Fold the finished document's counts into the global totals."""
        for lemma, count in doc_counts_local.items():
            per_doc_total[lemma] = per_doc_total.get(lemma, 0) + 1
            per_doc_sqrt[lemma] = per_doc_sqrt.get(lemma, 0.0) + count ** 0.5
        doc_counts_local.clear()

    with text_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if remaining == 0:
                # The previous document just ended.
                flush_document()
                current = next(doc_iter, None)
                if current is None:
                    break
                remaining = current[1]
            remaining -= 1

            words = line.split()
            if not words:
                continue

            for word in words:
                lemma = lemma_of(word)
                if lemma:
                    doc_counts_local[lemma] = doc_counts_local.get(lemma, 0) + 1

    # Flush the last document.
    flush_document()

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
