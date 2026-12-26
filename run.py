"""FastAPI app for looking up Russian words by frequency.

Mirrors the Basque EusFreqDict API so the two projects stay interchangeable:

    GET /api/freq?words=вода дом        -> per-word frequency records
    GET /api/top?limit=50                -> the most common lemmas
    GET /api/search?q=дом                -> lemmas containing a substring
    POST /api/lookup {"words": [...]}    -> one result per word, by source
    GET /                                -> a small HTML lookup page

The parquet file is loaded once at startup; every query is a polars scan
against the in-memory table.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import polars as pl
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from pymorphy3 import MorphAnalyzer

from spelling import everyday

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "assets" / "data.parquet"
TEMPLATES_DIR = PROJECT_DIR / "templates"

app = FastAPI(
    title="Russian Frequency Dictionary",
    description="Look up how common Russian words are, to prioritise what to study.",
)

data: pl.DataFrame | None = None
_morph: MorphAnalyzer | None = None


@lru_cache(maxsize=1)
def get_morph() -> MorphAnalyzer:
    """The pymorphy analyzer, created once and reused.

    Building it loads the OpenCorpora dictionary, which takes a second, so
    it is cached rather than constructed per request.
    """
    global _morph
    if _morph is None:
        _morph = MorphAnalyzer()
    return _morph


def normalise(word: str) -> str:
    """Reduce a word to the dictionary form used as the join key.

    So that ``делаю``, ``делал`` and ``делать`` all resolve to the single
    ``делать`` entry, and an already-dictionary word is returned unchanged.
    """
    word = word.strip().lower()
    if not word:
        return word
    parsed = get_morph().parse(word)
    if parsed:
        return everyday(parsed[0].normal_form)
    return word


def get_data() -> pl.DataFrame:
    """Return the loaded table, loading it on first use.

    Resolved through a function rather than at import time so tests can point
    it at a different file.
    """
    global data
    if data is None:
        if not DATA_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    "data.parquet not found. Build it first: uv run python build.py"
                ),
            )
        data = pl.read_parquet(DATA_PATH)
    return data


def get_known_words() -> set[str]:
    """The lemmas the user has marked as known in the dashboard.

    The state lives in its own SQLite store, not in the parquet, so it is
    read per request rather than baked into the cached table.
    """
    from dashboard.known import KnownStore

    return KnownStore().all()


def with_known_flags(frame: pl.DataFrame) -> pl.DataFrame:
    """Overlay the stored "known" state onto the table.

    The parquet carries the column as a default of False; the real state is
    the user's, and it changes as they tick words off.
    """
    known = get_known_words()
    if not known:
        return frame.with_columns(pl.lit(False).alias("known"))
    return frame.with_columns(
        pl.col("lemma").is_in(list(known)).alias("known")
    )


def _records(frame: pl.DataFrame) -> list[dict]:
    """Convert a frame to JSON-safe dicts (no NaN, no polars scalars)."""
    out = []
    for row in frame.iter_rows(named=True):
        clean = {}
        for key, value in row.items():
            if value is None:
                clean[key] = None
            elif isinstance(value, float):
                clean[key] = None if math_isnan(value) else value
            else:
                clean[key] = value
        out.append(clean)
    return out


def math_isnan(value: float) -> bool:
    return value != value


@app.get("/api/freq")
def get_freq(
    words: str = Query(..., description="Space-separated words"),
) -> JSONResponse:
    """Look up the frequency of one or more words.

    Inflected forms are accepted: ``делаю`` resolves to the ``делать``
    entry, because the table is keyed on dictionary forms.
    """
    frame = with_known_flags(get_data())
    wanted = [normalise(w) for w in words.split() if w.strip()]
    if not wanted:
        return JSONResponse([])

    result = (
        frame.filter(pl.col("lemma").is_in(wanted))
        .select(
            "lemma",
            "pos",
            "freq",
            "ipm",
            "rank",
            "gloss_en",
            "ipa",
            "syllables",
            "is_function_word",
            "in_anki",
            "known",
        )
        .sort("rank")
    )
    return JSONResponse(_records(result))


class LookupRequest(BaseModel):
    words: list[str] = Field(max_length=2000)


@app.post("/api/lookup")
def lookup(request: LookupRequest) -> JSONResponse:
    """Look up many words, with spoken and written frequency kept apart.

    Returns one entry per input word, in the same order, so a caller can match
    results to its text. Words that are not in the table have ``found: false``.

    Rates are per million. The podcast is too small for a rate, so it is a
    count. ``in_anki`` and ``known`` come from the live lists.
    """
    from dashboard.data import load_anki_words, with_base_forms

    lemmas = [normalise(word) for word in request.words]
    rows = {
        row["lemma"]: row
        for row in _records(
            get_data().filter(pl.col("lemma").is_in(list(set(lemmas)))).select(
                "lemma", "pos", "gloss_en", "ipa", "rank", "ipm",
                "ipm_opensub", "doc_freq", "freq_podcast",
                "ipm_wikipedia", "ipm_pushkin", "is_function_word",
            )
        )
    }
    anki = with_base_forms(load_anki_words())
    known = get_known_words()

    out = []
    for word, lemma in zip(request.words, lemmas):
        entry = {
            "word": word,
            "lemma": lemma,
            "found": lemma in rows,
            "in_anki": lemma in anki or word.strip().lower() in anki,
            "known": lemma in known,
        }
        if row := rows.get(lemma):
            entry |= {
                key: row[key]
                for key in ("pos", "gloss_en", "ipa", "rank", "ipm", "is_function_word")
            }
            entry["spoken"] = {
                "subtitles_ipm": row["ipm_opensub"],
                "films": row["doc_freq"],
                "podcast_count": row["freq_podcast"],
            }
            entry["written"] = {
                "wikipedia_ipm": row["ipm_wikipedia"],
                "childrens_ipm": row["ipm_pushkin"],
            }
        out.append(entry)
    return JSONResponse(out)


@app.get("/api/top")
def get_top(
    limit: int = Query(50, ge=1, le=1000, description="How many words to return"),
    pos: str | None = Query(None, description="Filter by part of speech"),
) -> JSONResponse:
    """Return the most common words, optionally filtered by part of speech."""
    frame = with_known_flags(get_data())
    if pos:
        frame = frame.filter(pl.col("pos") == pos.lower())
    result = frame.head(limit).select(
        "lemma", "pos", "freq", "ipm", "rank", "gloss_en", "syllables",
        "in_anki", "known",
    )
    return JSONResponse(_records(result))


@app.get("/api/search")
def search(
    q: str = Query(..., min_length=1, description="Substring to search for"),
    limit: int = Query(50, ge=1, le=1000),
) -> JSONResponse:
    """Find lemmas containing a substring.

    The needle is matched against the dictionary form, so an inflected
    query still finds the right entry.
    """
    frame = with_known_flags(get_data())
    needle = normalise(q)
    if not needle:
        return JSONResponse([])
    result = (
        frame.filter(pl.col("lemma").str.contains(needle, literal=True))
        .head(limit)
        .select(
            "lemma", "pos", "freq", "ipm", "rank", "gloss_en", "syllables",
            "in_anki", "known",
        )
        .sort("rank")
    )
    return JSONResponse(_records(result))


@app.get("/api/cd")
def get_cd(
    limit: int = Query(50, ge=1, le=1000),
    min_docs: int = Query(
        0, ge=0, description="Only words appearing in at least this many films"
    ),
    include_function_words: bool = Query(False),
) -> JSONResponse:
    """Return words ranked by contextual diversity.

    Contextual diversity is the number of distinct films a word appears in
    (weighted by a square root so that repeated use inside one film counts
    for less). It answers "how widely is this word used?" rather than "how
    often?", which is the better signal for a learner: a word spread across
    500 films is far more useful than one shouted 5,000 times in one.
    """
    frame = get_data()
    if not include_function_words:
        frame = frame.filter(~pl.col("is_function_word"))
    frame = frame.filter(pl.col("doc_freq") >= min_docs)
    result = frame.sort(["cd_score", "lemma"], descending=[True, False]).head(limit).select(
        "lemma", "pos", "freq", "ipm", "rank", "cd_rank", "doc_freq", "cd_score", "gloss_en"
    )
    return JSONResponse(_records(result))


@app.get("/api/deck")
def get_deck(
    limit: int = Query(100, ge=1, le=5000),
    skip: int = Query(0, ge=0),
    include_function_words: bool = Query(
        False, description="Also include prepositions/conjunctions"
    ),
) -> JSONResponse:
    """Return a study-ordered list of words.

    Ordered by blended frequency, which is exactly the "what should I learn
    next" ordering: the most useful words come first.
    """
    frame = get_data()
    if not include_function_words:
        frame = frame.filter(~pl.col("is_function_word"))
    result = frame.slice(skip, limit).select(
        "lemma", "pos", "freq", "ipm", "rank", "gloss_en", "syllables"
    )
    return JSONResponse(_records(result))


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the lookup page."""
    page = TEMPLATES_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>Template not found</h1>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))
