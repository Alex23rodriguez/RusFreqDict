"""Everyday spellings, and cards that hold another form of a word."""

import sys
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient
from pymorphy3 import MorphAnalyzer
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import build
import correct_spellings as cs
import restore_yo as yo
import run
from dashboard import data


def test_build_uses_the_everyday_spelling():
    lemmas, _ = build.lemmatise_surface_counts(
        [("счастья", 5), ("воскресенье", 1), ("проклятье", 1)], MorphAnalyzer())
    assert lemmas == ["счастье", "воскресенье", "проклятие"]


def test_rows_for_the_same_word_are_added_up():
    frame = pl.DataFrame({"lemma": ["ожерелие", "ожерелье", "дом"], "n": [3, 2, 1]})
    got = build.correct_spellings(frame)
    assert dict(got.rows()) == {"ожерелье": 5, "дом": 1}


def test_table_is_corrected_once():
    row = pl.read_parquet(build.DATA_PATH).filter(pl.col("lemma") == "дом")
    before = pl.concat([
        row, row.with_columns(pl.lit("ожерелие").alias("lemma")),
        row.with_columns(pl.lit("ожерелье").alias("lemma"))])
    extra = pl.DataFrame(
        {"lemma": ["ожерелье"], "gloss_en": ["necklace"], "ipa": [None], "audio": [None],
         "rank_wiktionary": [None], "pos_wiktionary": [None]})
    after = cs.correct(before, extra)
    fixed = after.filter(pl.col("lemma") == "ожерелье")
    assert set(after["lemma"]) == {"дом", "ожерелье"}
    assert fixed["freq_opensub"][0] == 2 * row["freq_opensub"][0]
    assert abs(fixed["ipm"][0] - 2 * row["ipm"][0]) < 1e-6
    assert fixed["gloss_en"][0] == "necklace"
    assert after.schema == before.schema
    assert cs.correct(after, extra).equals(after)


def test_cards_mark_their_base_form():
    assert data.with_base_forms({"волосы", "лучше"}) == {"волосы", "волос", "лучше"}


def test_api_finds_corrected_words():
    client = TestClient(run.app)
    for word, lemma in [("счастье", "счастье"), ("счастья", "счастье"),
                        ("воскресенье", "воскресенье"), ("делаю", "делать")]:
        found = client.get("/api/freq", params={"words": word}).json()
        assert [r["lemma"] for r in found] == [lemma]


def test_word_tab_finds_corrected_words():
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    box = next(t for t in at.text_input if "word" in t.label.lower() and t.key)
    box.set_value("счастье").run()
    assert not at.exception
    assert any("### счастье" in m.value for m in at.markdown)


def test_yo_is_restored_only_where_there_is_no_choice():
    morph = MorphAnalyzer()
    for word, want in {"еще": "ещё", "ребенок": "ребёнок", "черный": "чёрный", "небо": "небо",
                       "перед": "перед", "дом": "дом", "ещё": "ещё"}.items():
        assert build.restore_yo(word, morph) == want


def test_childrens_counts_move_to_the_word_with_yo():
    row = pl.read_parquet(build.DATA_PATH).filter(pl.col("lemma") == "дом")
    only_books = row.with_columns(
        pl.lit("еще").alias("lemma"), pl.lit(0.0).alias("ipm_opensub"),
        pl.lit(0.0).alias("ipm_wikipedia"), pl.lit(0.0).alias("ipm_podcast"))
    no_books = row.with_columns(
        pl.lit("ещё").alias("lemma"), pl.lit(0.0).cast(row.schema["ipm_pushkin"]).alias("ipm_pushkin"))
    after = yo.correct(pl.concat([row, only_books, no_books]), MorphAnalyzer())
    assert set(after["lemma"]) == {"дом", "ещё"}  # nothing was left under "еще"
    fixed = after.filter(pl.col("lemma") == "ещё")
    assert abs(fixed["ipm"][0] - row["ipm"][0]) < 1e-6
    assert yo.correct(after, MorphAnalyzer()).equals(after)
