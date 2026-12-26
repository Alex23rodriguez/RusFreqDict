"""The bulk lookup used by other projects."""

import pytest
from fastapi.testclient import TestClient

import run
from dashboard import data


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(data, "load_anki_words", lambda: {"волосы"})
    monkeypatch.setattr(run, "get_known_words", lambda: {"дом"})
    client = TestClient(run.app)
    return lambda *words: client.post("/api/lookup", json={"words": list(words)})


def test_one_result_per_word_in_order(ask):
    got = ask("Счастья", "ъъъъ", "делаю", "делаю").json()
    assert [r["lemma"] for r in got] == ["счастье", "ъъъъ", "делать", "делать"]
    assert [r["found"] for r in got] == [True, False, True, True]
    assert got[0]["word"] == "Счастья"


def test_sources_are_separate(ask):
    row = ask("любить").json()[0]
    assert row["spoken"]["subtitles_ipm"] > 0 and row["spoken"]["films"] > 0
    assert row["spoken"]["podcast_count"] == 28
    assert set(row["written"]) == {"wikipedia_ipm", "childrens_ipm"}


def test_flags_use_the_live_lists(ask):
    hair, house = ask("волос", "дом").json()
    assert (hair["in_anki"], hair["known"]) == (True, False)
    assert (house["in_anki"], house["known"]) == (False, True)


def test_empty_and_oversized_requests(ask):
    assert ask().json() == []
    assert ask(*["дом"] * 2001).status_code == 422
