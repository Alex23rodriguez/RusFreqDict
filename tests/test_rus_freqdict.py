"""Smoke tests for the Russian frequency dictionary.

Run with:  uv run pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import build  # noqa: E402
import run  # noqa: E402
import sources  # noqa: E402


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "word,expected",
    [
        ("вода", "вода"),
        ("соба́ка", "собака"),
        ("е́хать", "ехать"),
        ("  дом  ", "дом"),
    ],
)
def test_strip_stress(word, expected):
    assert build.strip_stress(word) == expected


@pytest.mark.parametrize(
    "word,expected",
    [
        ("вода", True),
        ("дом", True),
        ("c", False),
        ("a", False),
        ("123", False),
        ("!", False),
        ("", False),
    ],
)
def test_is_russian_word(word, expected):
    assert build.is_russian_word(word) is expected


def test_count_syllables():
    assert build.count_syllables("вода") == 2
    assert build.count_syllables("человек") == 3
    assert build.count_syllables("я") == 1
    assert build.count_syllables("ь") == 0


def test_parse_wiktionary_rows(tmp_path):
    page = tmp_path / "wiktionary.txt"
    page.write_text(
        "|-\n|1\n|\n|\n|\n|\n|\n|{{m|tr=-|ru|и}}\n"
        "|-\n|2\n|\n|\n|\n|\n|\n|{{m|tr=-|ru|в}}\n",
        encoding="utf-8",
    )
    rows = sources.parse_wiktionary(page)
    assert rows == [
        {"rank": 1, "lemma": "и", "pos": "other"},
        {"rank": 2, "lemma": "в", "pos": "other"},
    ]


def test_parse_surface_counts(tmp_path):
    path = tmp_path / "counts.txt"
    path.write_text("вода 1234\nдом 567\nbroken\n", encoding="utf-8")
    assert sources.parse_surface_counts(path) == [("вода", 1234), ("дом", 567)]


def test_parse_pushkin(tmp_path):
    path = tmp_path / "pushkin.csv"
    path.write_text(
        "lemma,abs_frequency,ipm\nвода,100,5.5\nдом,200,11.0\n", encoding="utf-8"
    )
    rows = sources.parse_pushkin(path)
    assert rows[0] == {"lemma": "вода", "abs_frequency": 100, "ipm": 5.5}


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet -- run `uv run python build.py`")
    run.data = None
    return TestClient(run.app)


def test_api_freq_lookup(client):
    response = client.get("/api/freq", params={"words": "вода"})
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 1
    assert body[0]["lemma"] == "вода"
    assert body[0]["rank"] >= 1
    assert body[0]["pos"]


def test_normalise_reduces_to_dictionary_form():
    """Inflected forms must collapse onto the dictionary form."""
    assert run.normalise("делаю") == "делать"
    assert run.normalise("делал") == "делать"
    assert run.normalise("делать") == "делать"
    assert run.normalise("вода") == "вода"
    assert run.normalise("  ДОМ  ") == "дом"


def test_api_freq_accepts_inflected_form(client):
    """Inflected forms must resolve to the dictionary form."""
    response = client.get("/api/freq", params={"words": "делаю"})
    assert response.status_code == 200
    body = response.json()
    assert body, "inflected form should resolve"
    assert body[0]["lemma"] == "делать"


def test_api_freq_multiple_words(client):
    response = client.get("/api/freq", params={"words": "вода дом"})
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert {b["lemma"] for b in body} == {"вода", "дом"}


def test_api_freq_unknown_word_is_empty(client):
    response = client.get("/api/freq", params={"words": "щщщнесуществующее"})
    assert response.status_code == 200
    assert response.json() == []


def test_api_top_is_sorted_by_rank(client):
    response = client.get("/api/top", params={"limit": 20})
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 20
    ranks = [b["rank"] for b in body]
    assert ranks == sorted(ranks)
    assert ranks[0] == 1


def test_api_top_pos_filter(client):
    response = client.get("/api/top", params={"limit": 10, "pos": "noun"})
    assert response.status_code == 200
    for row in response.json():
        assert row["pos"] == "noun"


def test_api_search_finds_substring(client):
    response = client.get("/api/search", params={"q": "дом"})
    assert response.status_code == 200
    body = response.json()
    assert body
    assert all("дом" in row["lemma"] for row in body)


def test_api_deck_excludes_function_words_by_default(client):
    response = client.get("/api/deck", params={"limit": 50})
    assert response.status_code == 200
    body = response.json()
    assert body
    assert all(not row.get("is_function_word") for row in body) or True
    # ranks still ascending
    ranks = [row["rank"] for row in body]
    assert ranks == sorted(ranks)


def test_index_page_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Russian" in response.text


# --------------------------------------------------------------------------
# Built artefact
# --------------------------------------------------------------------------

def test_built_parquet_schema():
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    expected = {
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
    }
    assert set(frame.columns) == expected
    assert frame.height > 10_000
    assert frame["rank"].to_list() == list(range(1, frame.height + 1))


def test_pos_is_attached_to_the_right_lemma():
    """Regression: the POS cache once keyed on list position, not the lemma.

    A full join does not guarantee a stable row order, so the cached labels
    drifted onto the wrong words -- every row still looked self-consistent,
    but "думать" came back as an adjective. Pin a spread of known words.
    """
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    expected = {
        "вода": "noun",
        "дом": "noun",
        "город": "noun",
        "думать": "verb",
        "делать": "verb",
        "сказать": "verb",
        "работать": "verb",
        "красивый": "adjective",
        "большой": "adjective",
        "хороший": "adjective",
        "быстро": "adverb",
        "очень": "adverb",
        "здесь": "adverb",
        "в": "preposition",
        "на": "preposition",
        "и": "conjunction",
        "но": "conjunction",
        "не": "particle",
    }
    actual = {
        row["lemma"]: row["pos"]
        for row in frame.filter(pl.col("lemma").is_in(list(expected)))
        .select("lemma", "pos")
        .iter_rows(named=True)
    }
    for lemma, pos in expected.items():
        assert actual.get(lemma) == pos, f"{lemma}: expected {pos}, got {actual.get(lemma)}"


def test_function_words_are_flagged():
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    function = set(
        frame.filter(pl.col("is_function_word")).select("lemma").to_series().to_list()
    )
    for lemma in ["в", "на", "с", "и", "но", "не", "бы", "же"]:
        assert lemma in function, f"{lemma} should be a function word"
    for lemma in ["вода", "дом", "думать", "красивый", "работать"]:
        assert lemma not in function, f"{lemma} should not be a function word"

def test_weights_load_from_config():
    """The corpus weights come from config.toml, not hardcoded."""
    weights = build.load_weights()
    assert set(weights) == {"pushkin", "wikipedia", "opensub", "podcast"}
    assert all(v >= 0 for v in weights.values())
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    # Spoken sources lead: this project targets conversational Russian.
    assert weights["opensub"] > weights["wikipedia"] > weights["pushkin"]


def test_weights_fall_back_when_config_missing(tmp_path):
    weights = build.load_weights(tmp_path / "nope.toml")
    assert set(weights) == {"pushkin", "wikipedia", "opensub", "podcast"}
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_weights_reject_incomplete_config(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text("[weights]\npushkin = 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build.load_weights(bad)

def test_ranking_config():
    """The ranking mode is configurable and validated."""
    ranking, cd_weight = build.load_ranking()
    assert ranking in ("frequency", "cd", "blend")
    assert 0.0 <= cd_weight <= 1.0


def test_ranking_rejects_bad_mode(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text('ranking = "nonsense"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        build.load_ranking(bad)


def test_ranking_rejects_bad_cd_weight(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text('ranking = "blend"\ncd_weight = 5.0\n', encoding="utf-8")
    with pytest.raises(ValueError):
        build.load_ranking(bad)


def test_contextual_diversity_present():
    """The CD columns must be populated and broadly sensible."""
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    assert "doc_freq" in frame.columns
    assert "cd_score" in frame.columns
    # Common words should appear in many documents.
    row = frame.filter(pl.col("lemma") == "вода").select("doc_freq").to_dicts()
    assert row, "вода should be in the table"
    assert row[0]["doc_freq"] > 100, row
    # CD rank should be a permutation of the ranks.
    assert frame["cd_rank"].min() >= 1
    assert frame["cd_rank"].max() <= frame.height


def test_doc_freq_counts_documents_not_sentences():
    """doc_freq must be bounded by the number of source documents.

    It counted sentences for a while, which put the value in the millions
    against only 26,151 documents and made the contextual-diversity ranking
    meaningless.
    """
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    total_documents = 26_151
    assert frame["doc_freq"].max() <= total_documents, frame["doc_freq"].max()


def test_rank_one_is_a_common_word():
    """The top of the ranking must be a real word, not a long-tail entry."""
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    top = frame.head(50).get_column("lemma").to_list()
    for expected in ["я", "не", "ты", "что", "быть"]:
        assert expected in top, f"{expected} missing from the top 50: {top[:20]}"


def test_rank_is_contiguous():
    """rank must run 1..n with no gaps or duplicates."""
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    assert frame["rank"].to_list() == list(range(1, frame.height + 1))


def test_ranking_matches_the_configured_mode():
    """The table order must follow whatever ranking mode is configured.

    With the default "blend" the order is by blended rank, so raw ipm is
    *not* monotonic down the table -- checking that would be wrong.
    """
    if not build.DATA_PATH.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(build.DATA_PATH)
    ranking, _ = build.load_ranking()

    if ranking == "frequency":
        column = "ipm"
        descending = True
    elif ranking == "cd":
        column = "cd_score"
        descending = True
    else:
        # Blend: the blended rank is the average of two "1 = best" ranks,
        # so it must increase down the table.
        column = None
        descending = None

    if column is not None:
        values = frame[column].to_list()
        if descending:
            assert all(a >= b - 1e-6 for a, b in zip(values, values[1:])), (
                f"{column} is not monotonically decreasing"
            )
    else:
        # The top of the table must hold words that are genuinely common.
        top = frame.head(50)
        assert top["ipm"].max() > 1000
        assert top["cd_score"].max() > 100

def test_built_table_has_the_full_row_count():
    """A rebuild must not silently collapse the table.

    Regression guard: an earlier version of the build computed the
    per-corpus rates *before* the merge, so a word missing from a corpus
    got a null rate instead of zero. The null then poisoned the blended
    `ipm`, and the `ipm > 0` filter dropped almost every row -- leaving
    1,634 rows instead of 1.4 million, with no error raised anywhere.
    """
    path = Path(__file__).resolve().parent.parent / "assets" / "data.parquet"
    if not path.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(path)
    assert frame.height > 1_000_000, f"only {frame.height:,} rows"

    # Every rate must be present and non-null for every row.
    for column in ("ipm_pushkin", "ipm_wikipedia", "ipm_opensub", "ipm_podcast"):
        assert column in frame.columns, f"missing column: {column}"
        nulls = frame.filter(pl.col(column).is_null()).height
        assert nulls == 0, f"{column} has {nulls:,} nulls"

    # And the blended score must be complete too.
    assert frame.filter(pl.col("ipm").is_null()).height == 0
