"""The timer job that copies the deck's words to the dashboard."""

import sys

import pytest

from scripts import sync_anki_words as sync


def _run(monkeypatch, path, words, *flags):
    def fake_call(action, key, **params):
        if action == "findNotes":
            return list(range(len(words)))
        return [{"fields": {"Word": {"value": words[i]}}} for i in params["notes"]]

    monkeypatch.setenv("ANKICONNECT_KEY", "test")
    monkeypatch.setattr(sync, "call", fake_call)
    monkeypatch.setattr(sys, "argv", ["sync", "--output", str(path), *flags])
    return sync.main()


def _read(path):
    return path.read_text(encoding="utf-8").split()


def test_adds_and_removes_words(monkeypatch, tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("дом\nдробный\n", encoding="utf-8")
    assert _run(monkeypatch, path, ["дом", "<b>Но́вый</b>"]) == 0
    assert _read(path) == ["дом", "новый"]


@pytest.mark.parametrize("words", [[], ["дом"]])
def test_suspicious_result_keeps_the_old_list(monkeypatch, tmp_path, words):
    path = tmp_path / "words.txt"
    path.write_text("вода\nдом\nлес\n", encoding="utf-8")
    assert _run(monkeypatch, path, words) == 1
    assert _read(path) == ["вода", "дом", "лес"]


def test_force_accepts_a_smaller_list_but_never_an_empty_one(monkeypatch, tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("вода\nдом\nлес\n", encoding="utf-8")
    assert _run(monkeypatch, path, ["дом"], "--force") == 0
    assert _read(path) == ["дом"]
    assert _run(monkeypatch, path, [], "--force") == 1
    assert _read(path) == ["дом"]


def test_unreachable_anki_keeps_the_old_list(monkeypatch, tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("дом\n", encoding="utf-8")
    monkeypatch.setenv("ANKICONNECT_KEY", "test")
    monkeypatch.setattr(sync, "URL", "http://127.0.0.1:9/")
    monkeypatch.setattr(sys, "argv", ["sync", "--output", str(path)])
    assert sync.main() == 1
    assert _read(path) == ["дом"]


def test_dry_run_writes_nothing(monkeypatch, tmp_path):
    path = tmp_path / "words.txt"
    assert _run(monkeypatch, path, ["дом"], "--dry-run") == 0
    assert not path.exists()
