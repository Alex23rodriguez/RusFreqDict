"""Tests for the enrichment pass and the dashboard query layer.

The dashboard's Streamlit UI is not exercised here -- the logic is pulled
into `dashboard/queries.py` and `enrich.py` so it can be tested directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import enrich  # noqa: E402
from dashboard import queries  # noqa: E402


# ---------------------------------------------------------------------------
# Enrichment: template parsing
# ---------------------------------------------------------------------------

def test_clean_template_arg_strips_annotations():
    assert enrich.clean_template_arg("вода́<t:water>") == "вода"
    assert enrich.clean_template_arg("вода́") == "вода"
    assert enrich.clean_template_arg(None) == ""
    assert enrich.clean_template_arg("") == ""


def test_base_key_normalises():
    assert enrich.base_key("вода́") == "вода"
    assert enrich.base_key("  ДОМ  ") == "дом"
    # Stress marks and case are both normalised away.
    assert enrich.base_key("ВОДА́") == "вода"


def test_is_cognate_target_only_wanted_languages():
    for lang in ("en", "es", "fr", "de", "it"):
        assert enrich.is_cognate_target(lang)
    for lang in ("uk", "pl", "cs", "la", None):
        assert not enrich.is_cognate_target(lang)


def test_extract_record_reads_cognates():
    record = {
        "etymology_templates": [
            {"name": "cog", "args": {"1": "en", "2": "know", "4": "to know"}},
            {"name": "cog", "args": {"1": "uk", "2": "знати", "4": ""}},
        ],
    }
    out = enrich.extract_record(record)
    # Only the wanted languages survive.
    assert out["cognate_langs"] == ["en"]
    assert out["cognates"] == [
        {"lang": "en", "word": "know", "gloss": "to know"}
    ]


def test_extract_record_reads_root():
    record = {
        "etymology_templates": [
            {"name": "root", "args": {"1": "ru", "2": "ine-pro", "3": "*wed-"}}
        ]
    }
    out = enrich.extract_record(record)
    assert out["root"] == "*wed-"


def test_extract_record_reads_affix():
    record = {
        "etymology_templates": [
            {
                "name": "af",
                "args": {"1": "ru", "2": "вода́<t:water>", "3": "-ка<pos:diminutive>"},
            }
        ]
    }
    out = enrich.extract_record(record)
    assert out["base_word"] == "вода"
    assert out["morpheme"] == "-ка"
    assert out["morpheme_type"] == "suffix"


def test_extract_record_classifies_prefix():
    record = {
        "etymology_templates": [
            {"name": "af", "args": {"1": "ru", "2": "по-", "3": "по-"}}
        ]
    }
    out = enrich.extract_record(record)
    assert out["morpheme_type"] in ("prefix", "infix")


def test_extract_record_reads_related_and_morphemes():
    record = {
        "related": [
            {"word": "телефони́ст", "tags": ["animate", "masculine"]},
            {"word": "теле-", "tags": []},
            {"word": "-фо́н", "tags": ["masculine"]},
        ]
    }
    out = enrich.extract_record(record)
    # Stress marks are stripped so the words join the frequency table's
    # own (unaccented) lemmas.
    assert "телефонист" in out["related_words"]
    assert "теле-" in out["morphemes"]
    assert "-фон" in out["morphemes"]


def test_extract_record_reads_examples():
    record = {
        "senses": [
            {
                "examples": [
                    {"text": "на воде́ и на су́ше", "translation": "by sea and by land"}
                ]
            }
        ]
    }
    out = enrich.extract_record(record)
    assert out["examples"] == [
        {"ru": "на воде́ и на су́ше", "en": "by sea and by land"}
    ]


def test_extract_record_reads_source_language():
    record = {
        "etymology_templates": [
            {"name": "der", "args": {"1": "ru", "2": "fr", "3": "téléphone"}}
        ]
    }
    out = enrich.extract_record(record)
    assert out["etymology_source"] == "fr:téléphone"


# ---------------------------------------------------------------------------
# Enrichment: families
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_enrichment() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "lemma": ["водка", "ручка", "вода", "палочка", "телефон"],
            "base_word": ["вода", "рука", "", "палка", ""],
            "morpheme": ["-ка", "-ка", "", "-ка", ""],
            "morpheme_type": ["suffix", "suffix", "", "suffix", ""],
            "root": ["", "", "*wed-", "", ""],
        }
    )


def test_build_families_groups_by_morpheme(sample_enrichment):
    families = enrich.build_families(sample_enrichment)
    suffixes = families.filter(pl.col("kind") == "suffix")
    assert suffixes.height == 1
    members = suffixes.get_column("members").to_list()[0]
    assert members == ["водка", "палочка", "ручка"]


def test_build_families_groups_by_root(sample_enrichment):
    families = enrich.build_families(sample_enrichment)
    roots = families.filter(pl.col("kind") == "root")
    assert roots.height == 1
    assert roots.get_column("family").to_list()[0] == "*wed-"


def test_build_base_relations_inverts(sample_enrichment):
    bases = enrich.build_base_relations(sample_enrichment)
    rows = {
        row["derived"]: row["base_key"]
        for row in bases.iter_rows(named=True)
    }
    assert rows["водка"] == "вода"
    assert rows["ручка"] == "рука"
    # A word with no base is not in the relation.
    assert "вода" not in rows


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "lemma": ["я", "вода", "делать", "окно", "быть", "стол"],
            "pos": ["pronoun", "noun", "verb", "noun", "verb", "noun"],
            "rank": [1, 2, 3, 4, 5, 6],
            "ipm": [28554.0, 466.0, 771.0, 876.0, 11548.0, 300.0],
            "cd_score": [320142.0, 900.0, 1200.0, 1500.0, 172193.0, 800.0],
            "doc_freq": [26115, 20000, 24000, 25000, 26123, 18000],
            "syllables": [1, 2, 2, 2, 1, 1],
            "length": [1, 4, 6, 4, 4, 4],
            "gloss_en": ["I", "water", "to do", "window", "to be", "table"],
            "is_function_word": [False, False, False, False, False, False],
            "is_cognate": [False, True, False, True, False, False],
            "cognate_en": [False, True, False, False, False, False],
            "cognate_es": [False, False, False, True, False, False],
            "in_anki": [False, True, False, False, False, False],
            "freq_wikipedia": [100, 200, 300, 400, 500, 600],
            "freq_opensub": [1000, 2000, 3000, 4000, 5000, 6000],
            "freq_podcast": [10, 20, 30, 40, 50, 60],
            "freq_pushkin": [1, 2, 3, 4, 5, 6],
        }
    )


def test_filter_by_pos(sample_table):
    out = queries.filter_browse(sample_table, pos=["noun"])
    assert out.get_column("lemma").to_list() == ["вода", "окно", "стол"]


def test_filter_by_cognate_language(sample_table):
    out = queries.filter_browse(sample_table, cognate_langs=["en"])
    assert out.get_column("lemma").to_list() == ["вода"]
    out = queries.filter_browse(sample_table, cognate_langs=["es"])
    assert out.get_column("lemma").to_list() == ["окно"]


def test_filter_by_doc_freq(sample_table):
    out = queries.filter_browse(sample_table, min_docs=24000)
    assert "вода" not in out.get_column("lemma").to_list()
    assert "быть" in out.get_column("lemma").to_list()


def test_filter_by_max_syllables(sample_table):
    out = queries.filter_browse(sample_table, max_syllables=1)
    assert set(out.get_column("lemma").to_list()) == {"я", "быть", "стол"}


def test_filter_by_search_matches_russian_and_english(sample_table):
    out = queries.filter_browse(sample_table, search="во")
    assert out.get_column("lemma").to_list() == ["вода"]
    out = queries.filter_browse(sample_table, search="wind")
    assert out.get_column("lemma").to_list() == ["окно"]


def test_top_words_by_source():
    """Each source contributes its own top words."""
    from dashboard import data

    zero = [0.0] * 6
    table = pl.DataFrame({
        "lemma": ["дом", "вода", "лес", "любить", "люблю", "Москвы"],
        "rank": [1, 2, 3, 4, 5, 6],
        "ipm_pushkin": [9.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "ipm_wikipedia": [5.0, 5.0, 5.0, 0.0, 0.0, 0.0],
        "ipm_opensub": zero,
        "freq_podcast": [2, 0, 0, 1, 3, 1],
        "rank_wiktionary": [None, None, 1, 9, None, None],
    })
    top = data.top_words_by_source(table, size=1)
    assert top["Children's lit."] == {"дом"}
    # A tie goes to the better overall rank.
    assert top["Wikipedia"] == {"дом"}
    # A source without the word contributes nothing.
    assert top["Subtitles"] == set()
    # Podcast forms count towards their dictionary word: 1 + 3 beats 2.
    assert top["Podcast"] == {"любить"}
    assert top["Wiktionary"] == {"лес"}


def test_filter_by_starting_rank(sample_table):
    ranks = sorted(sample_table["rank"].to_list())
    out = queries.filter_browse(sample_table, min_rank=ranks[2])
    assert sorted(out["rank"].to_list()) == ranks[2:]
    assert queries.filter_browse(sample_table, min_rank=1).height == sample_table.height


def test_filter_by_anki(sample_table):
    out = queries.filter_browse(sample_table, only_anki=True)
    assert out.get_column("lemma").to_list() == ["вода"]
    out = queries.filter_browse(sample_table, not_anki=True)
    assert "вода" not in out.get_column("lemma").to_list()


def test_filter_by_content_words(sample_table):
    sample = sample_table.with_columns(
        pl.Series("is_function_word", [False, False, False, False, True, False])
    )
    out = queries.filter_browse(sample, only_content=True)
    assert "быть" not in out.get_column("lemma").to_list()


def test_sort_browse_ascending_and_descending(sample_table):
    out = queries.sort_browse(sample_table, "ipm", descending=False)
    ipms = out.get_column("ipm").to_list()
    assert ipms == sorted(ipms)
    out = queries.sort_browse(sample_table, "ipm", descending=True)
    ipms = out.get_column("ipm").to_list()
    assert ipms == sorted(ipms, reverse=True)


def test_sort_browse_falls_back_on_unknown_column(sample_table):
    out = queries.sort_browse(sample_table, "not_a_column")
    assert out.height == sample_table.height


def test_cognate_rows_adds_language_name():
    rows = queries.cognate_rows([{"lang": "en", "word": "door", "gloss": ""}])
    assert rows[0]["lang_name"] == "English"
    assert rows[0]["word"] == "door"


def test_corpus_breakdown_is_sorted_by_count():
    rows = queries.corpus_breakdown(
        {"freq_wikipedia": 10, "freq_opensub": 100, "freq_podcast": 5, "freq_pushkin": 1}
    )
    assert [r["source"] for r in rows] == [
        "Subtitles", "Wikipedia", "Podcast", "Children's lit."
    ]
    assert rows[0]["count"] == 100


def test_corpus_breakdown_handles_missing_values():
    rows = queries.corpus_breakdown({"freq_wikipedia": 10})
    assert sum(r["count"] for r in rows) == 10


# ---------------------------------------------------------------------------
# Built artefact
# ---------------------------------------------------------------------------

def test_built_table_has_cognate_flags():
    """The flat cognate flags live on the main table, so the explorer can
    filter by them without a join."""
    path = Path(__file__).resolve().parent.parent / "assets" / "data.parquet"
    if not path.exists():
        pytest.skip("data.parquet not built yet")
    frame = pl.read_parquet(path)
    for column in [
        "is_cognate", "cognate_en", "cognate_es", "cognate_fr",
        "cognate_de", "cognate_it", "in_anki",
    ]:
        assert column in frame.columns, f"missing column: {column}"


def test_enrichment_file_has_the_detailed_columns():
    """The list-valued columns live in their own file."""
    path = Path(__file__).resolve().parent.parent / "assets" / "enrichment.parquet"
    if not path.exists():
        pytest.skip("enrichment.parquet not built yet")
    frame = pl.read_parquet(path)
    for column in [
        "lemma", "cognate_langs", "cognates", "root", "base_word",
        "morpheme", "morpheme_type", "related_words", "examples",
        "etymology_text", "etymology_source",
    ]:
        assert column in frame.columns, f"missing column: {column}"
    # One row per lemma.
    assert frame.height == frame["lemma"].n_unique()


def test_cognate_flags_are_consistent():
    path = Path(__file__).resolve().parent.parent / "assets" / "enrichment.parquet"
    if not path.exists():
        pytest.skip("enrichment.parquet not built yet")
    frame = pl.read_parquet(path)
    for lang in ("en", "es", "fr", "de", "it"):
        flagged = frame.filter(pl.col(f"cognate_{lang}")).height
        listed = frame.filter(pl.col("cognate_langs").list.contains(lang)).height
        assert flagged == listed, f"cognate_{lang} flag disagrees with cognate_langs"
    # Any cognate language implies is_cognate.
    assert (
        frame.filter(pl.col("is_cognate") & ~pl.col("cognate_langs").list.len().gt(0)).height
        == 0
    )


def test_main_table_cognate_flags_match_the_enrichment():
    """The flags copied onto the main table must agree with the source."""
    root = Path(__file__).resolve().parent.parent / "assets"
    if not (root / "enrichment.parquet").exists():
        pytest.skip("enrichment.parquet not built yet")
    table = pl.read_parquet(root / "data.parquet")
    enrichment = pl.read_parquet(root / "enrichment.parquet")

    # The enrichment covers every Wiktionary entry, which includes a few
    # hundred lemmas with no frequency anywhere (morphemes like "-аж" and
    # rare words dropped by the ipm filter). Those are not in the main
    # table, so the enrichment is a superset. Every word that *is* in the
    # table must carry the same flag in both.
    for lang in ("en", "es", "fr", "de", "it"):
        in_table = set(table.filter(pl.col(f"cognate_{lang}"))["lemma"].to_list())
        in_enrichment = set(
            enrichment.filter(pl.col(f"cognate_{lang}"))["lemma"].to_list()
        )
        assert in_table <= in_enrichment, (
            f"cognate_{lang} flagged in the table but not in the enrichment: "
            f"{sorted(in_table - in_enrichment)[:5]}"
        )

# ---------------------------------------------------------------------------
# Anki hookup
# ---------------------------------------------------------------------------

def test_strip_html():
    import anki_hooks

    assert anki_hooks.strip_html("<b>есть</b>") == "есть"
    assert anki_hooks.strip_html("a &amp; b") == "a & b"
    assert anki_hooks.strip_html("  plain  ") == "plain"


def test_normalise_strips_case_and_stress():
    import anki_hooks

    assert anki_hooks.normalise("СОБАКА") == "собака"
    assert anki_hooks.normalise("спа́ть") == "спать"
    assert anki_hooks.normalise("  ДОМ  ") == "дом"


def test_normalise_keeps_short_i_and_yo():
    """й and ё are letters, not a letter plus a stress mark."""
    import unicodedata

    import anki_hooks

    assert anki_hooks.normalise("Но́вый") == "новый"
    assert anki_hooks.normalise("щёки") == "щёки"
    # The same words typed with separate combining marks.
    assert anki_hooks.normalise(unicodedata.normalize("NFD", "новый")) == "новый"
    assert anki_hooks.normalise(unicodedata.normalize("NFD", "щёки")) == "щёки"


def test_words_from_collection(tmp_path):
    """Read the words out of a synthetic Anki collection."""
    import sqlite3

    import anki_hooks

    sep = "\x1f"
    path = tmp_path / "collection.anki2"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE notes (id INTEGER PRIMARY KEY, mid INTEGER, mod INTEGER,"
        " usn INTEGER, tags TEXT, flds TEXT, sfld INTEGER, csum INTEGER,"
        " flags INTEGER, data TEXT)"
    )
    connection.execute(
        "CREATE TABLE cards (id INTEGER PRIMARY KEY, nid INTEGER, did INTEGER,"
        " ord INTEGER, mod INTEGER, usn INTEGER, type INTEGER, queue INTEGER,"
        " due INTEGER, ivl INTEGER, factor INTEGER, reps INTEGER, lapses INTEGER,"
        " left INTEGER, odue INTEGER, odid INTEGER, flags INTEGER, data TEXT)"
    )
    connection.execute("CREATE TABLE decks (id INTEGER PRIMARY KEY, name TEXT)")
    connection.execute("CREATE TABLE notetypes (id INTEGER PRIMARY KEY, name TEXT)")
    connection.execute(
        "CREATE TABLE fields (id INTEGER PRIMARY KEY, ntid INTEGER, name TEXT,"
        " ord INTEGER)"
    )
    connection.execute("INSERT INTO notetypes VALUES (1, 'Basic')")
    connection.execute("INSERT INTO fields VALUES (1, 1, 'Word', 0)")
    connection.execute("INSERT INTO fields VALUES (2, 1, 'SentenceFull', 1)")
    connection.execute("INSERT INTO decks VALUES (1, 'Russian')")
    connection.execute("INSERT INTO decks VALUES (2, 'Spanish')")

    notes = [
        (1, f"вода{sep}water here"),
        (2, f"СОБАКА{sep}dog here"),
        (3, f"спа́ть{sep}to sleep"),
        (4, f"<b>есть</b>{sep}to eat"),
    ]
    for nid, flds in notes:
        connection.execute(
            "INSERT INTO notes VALUES (?, 1, 0, 0, '', ?, 0, 0, 0, '')",
            (nid, flds),
        )
        deck = 1 if nid <= 3 else 2
        connection.execute(
            "INSERT INTO cards VALUES (?, ?, ?, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,"
            " 0, 0, 0, '')",
            (nid, nid, deck),
        )
    connection.commit()
    connection.close()

    words = anki_hooks.words_from_collection(path)
    assert words == {"вода", "собака", "спать", "есть"}

    russian = anki_hooks.words_from_collection(path, deck="Russian")
    assert russian == {"вода", "собака", "спать"}

    with pytest.raises(ValueError):
        anki_hooks.words_from_collection(path, deck="Nonexistent")


def test_write_and_read_anki_words(tmp_path):
    import anki_hooks
    from dashboard import data

    path = tmp_path / "anki_words.txt"
    anki_hooks.write_words({"вода", "дом"}, path)
    assert path.read_text(encoding="utf-8").split() == ["вода", "дом"]

# ---------------------------------------------------------------------------
# Weights: the blend must react to the weights, not reuse the stored rank
# ---------------------------------------------------------------------------

def _weight_test_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "lemma": ["a", "b", "c", "d"],
            "ipm": [100.0, 90.0, 80.0, 70.0],
            "cd_score": [10.0, 200.0, 30.0, 400.0],
            "rank": [1, 2, 3, 4],
            "cd_rank": [4, 2, 3, 1],
            "ipm_pushkin": [0.0, 0.0, 0.0, 0.0],
            "ipm_wikipedia": [100.0, 90.0, 80.0, 70.0],
            "ipm_opensub": [0.0, 0.0, 0.0, 0.0],
            "ipm_podcast": [0.0, 0.0, 0.0, 0.0],
        }
    )


def test_rerank_uses_the_new_weights():
    """Changing the weights has to change the ranking.

    The bug this guards against: the blend averaged the *stored* `rank`
    column with `cd_rank`, so moving the sliders changed nothing.
    """
    from dashboard import queries

    table = _weight_test_table()

    # With the spread weight at zero the frequency order is restored.
    out_freq = queries.rerank(
        table,
        weights={"pushkin": 0.0, "wikipedia": 1.0, "opensub": 0.0, "podcast": 0.0},
        ranking="blend",
        cd_weight=0.0,
    )
    assert out_freq.get_column("lemma").to_list()[:2] == ["a", "b"]

    # Weighting the subtitles instead must reorder the words.
    out_subs = queries.rerank(
        table.with_columns(pl.Series("ipm_opensub", [0.0, 0.0, 0.0, 1000.0])),
        weights={"pushkin": 0.0, "wikipedia": 0.0, "opensub": 1.0, "podcast": 0.0},
        ranking="frequency",
        cd_weight=0.5,
    )
    assert out_subs.get_column("lemma").to_list()[0] == "d"


def test_rerank_treats_a_missing_corpus_as_zero():
    """A null corpus count must not poison the weighted score.

    The podcast corpus covers only about 7,800 words, so `freq_podcast` is
    null for 99.5% of the table. With the null left in, the whole weighted
    score was null and the sort silently fell back to the stored ranking.
    """
    from dashboard import queries

    table = _weight_test_table().with_columns(
        pl.Series("ipm_podcast", [None, None, None, None], dtype=pl.Float64)
    )

    out = queries.rerank(
        table,
        weights={"pushkin": 0.0, "wikipedia": 1.0, "opensub": 0.0, "podcast": 0.5},
        ranking="frequency",
        cd_weight=0.5,
    )
    scores = out.get_column("weighted_ipm").to_list()
    assert all(score is not None for score in scores), "weighted score has nulls"
    assert out.get_column("lemma").to_list()[0] == "a"


def test_rerank_weights_rates_not_raw_counts():
    """The weights apply to per-corpus rates.

    Raw counts would let the largest corpus swamp the others regardless of
    the weight it was given -- the podcast transcript has a few thousand
    tokens against OpenSubtitles' hundreds of millions.
    """
    from dashboard import queries

    # "a" wins on raw counts, "d" wins on rates.
    table = _weight_test_table().with_columns(
        pl.Series("ipm_opensub", [0.0, 0.0, 0.0, 500.0])
    )
    out = queries.rerank(
        table,
        weights={"pushkin": 0.0, "wikipedia": 0.0, "opensub": 1.0, "podcast": 0.0},
        ranking="frequency",
        cd_weight=0.5,
    )
    assert out.get_column("lemma").to_list()[0] == "d"

def test_cognate_label_names_the_languages():
    frame = pl.DataFrame(
        {
            "lemma": ["вода", "дом", "окно"],
            "cognate_en": [True, False, True],
            "cognate_es": [False, False, True],
            "cognate_fr": [False, False, False],
            "cognate_de": [True, False, False],
            "cognate_it": [False, False, False],
        }
    )
    out = queries.cognate_label(frame)
    labels = dict(zip(out["lemma"].to_list(), out["cognate"].to_list()))
    assert labels["вода"] == "en de"
    assert labels["дом"] == ""
    assert labels["окно"] == "en es"
