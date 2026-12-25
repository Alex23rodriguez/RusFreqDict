"""End-to-end tests of the dashboard UI, using Streamlit's AppTest.

These drive the actual app -- the same code path a browser hits -- so a
regression in the widget wiring shows up here rather than in the browser.

AppTest flattens the four tabs into one element tree, so the tests
address widgets by their key rather than by which tab they live in.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def run() -> AppTest:
    """Load the app and return it in a clean state."""
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    if at.exception:
        raise AssertionError(f"app raised on load: {at.exception[0].message}")
    return at


def texts(at: AppTest) -> str:
    """Every piece of text the app rendered."""
    parts = []
    for group in (at.markdown, at.caption, at.info, at.warning, at.error):
        for element in group:
            parts.append(str(element.value))
    return "\n".join(parts)


@pytest.fixture(scope="module")
def app() -> AppTest:
    return run()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def test_app_loads_without_error(app: AppTest):
    assert not app.exception
    assert len(app.title) == 1
    assert "Russian Frequency Dictionary" in app.title[0].value


def test_all_tabs_are_present(app: AppTest):
    assert len(app.tabs) == 5
    labels = [tab.label for tab in app.tabs]
    assert labels == ["Explorer", "Word", "Known", "Morphology", "Weights"]


def test_explorer_shows_the_browse_slice(app: AppTest):
    text = texts(app)
    assert "20,000 words match" in text
    assert "20,000 in the browse slice" in text


def test_dataframe_has_the_expected_columns(app: AppTest):
    # The first dataframe is the explorer's.
    frame = app.dataframe[0].value
    for column in ["lemma", "pos", "rank", "ipm", "doc_freq", "syllables",
                   "gloss_en", "cognate", "in_anki"]:
        assert column in frame.columns, f"missing column: {column}"


def test_explorer_shows_every_matching_row(app: AppTest):
    """The whole 20,000 must be browsable, not just the first page."""
    frame = app.dataframe[0].value
    assert frame.shape[0] == 20_000


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def test_search_filter_narrows_the_result():
    at = run()
    at.text_input(key="search").set_value("вода").run()
    assert not at.exception
    assert "20,000 words match" not in texts(at)
    frame = at.dataframe[0].value
    assert frame.shape[0] < 20_000
    assert "вода" in set(frame["lemma"])


def test_search_matches_the_english_gloss():
    at = run()
    at.text_input(key="search").set_value("water").run()
    assert not at.exception
    assert "вода" in set(at.dataframe[0].value["lemma"])


def test_start_from_rank_applies_to_explorer_and_known():
    at = run()
    at.number_input(key="min_rank").set_value(5000).run()
    assert not at.exception
    explorer = at.dataframe[0].value
    assert explorer["rank"].iloc[0] == 5000
    assert explorer["rank"].min() == 5000
    assert explorer.shape[0] == 15_001
    # The Known tab lists the same words, from the same starting point.
    known = [d.value for d in at.dataframe if list(d.value.columns) == ["lemma", "known"]]
    assert known, "the Known table was not rendered"
    assert known[0]["lemma"].iloc[0] == explorer["lemma"].iloc[0]


def test_cognate_filter_narrows_the_result():
    at = run()
    at.multiselect(key="cognate_langs").set_value(["English"]).run()
    assert not at.exception
    text = texts(at)
    assert "20,000 words match" not in text
    frame = at.dataframe[0].value
    assert frame.shape[0] > 0
    # The cognate column names the languages; with English selected every
    # row must list "en".
    assert all("en" in str(value) for value in frame["cognate"])


def test_pos_filter_narrows_the_result():
    at = run()
    at.multiselect(key="pos").set_value(["noun"]).run()
    assert not at.exception
    assert "20,000 words match" not in texts(at)
    frame = at.dataframe[0].value
    assert set(frame["pos"]) == {"noun"}


def test_content_word_filter_excludes_function_words():
    at = run()
    at.checkbox(key="only_content").set_value(True).run()
    assert not at.exception
    frame = at.dataframe[0].value
    # Function words like "в" and "на" are excluded.
    assert "в" not in set(frame["lemma"])


def test_syllable_filter_works():
    at = run()
    at.slider(key="max_syllables").set_value(2).run()
    assert not at.exception
    frame = at.dataframe[0].value
    assert frame["syllables"].max() <= 2


def test_min_films_filter_works():
    at = run()
    at.slider(key="min_docs").set_value(25_000).run()
    assert not at.exception
    frame = at.dataframe[0].value
    assert frame["doc_freq"].min() >= 25_000


# ---------------------------------------------------------------------------
# The word tab
# ---------------------------------------------------------------------------

def test_word_tab_shows_the_insights():
    at = run()
    at.text_input(key="word_query").set_value("вода").run()
    assert not at.exception
    text = texts(at)
    assert "вода" in text
    assert "Where the frequency comes from" in text
    assert "Cognates" in text
    assert "Etymology" in text


def test_word_tab_resolves_inflected_forms():
    at = run()
    at.text_input(key="word_query").set_value("делаю").run()
    assert not at.exception
    text = texts(at)
    assert "делать" in text


def test_word_tab_warns_on_an_unknown_word():
    at = run()
    at.text_input(key="word_query").set_value("xyzzy").run()
    assert not at.exception
    assert any("not in the table" in w.value for w in at.warning)


# ---------------------------------------------------------------------------
# The morphology tab
# ---------------------------------------------------------------------------

def test_morphology_tab_lists_families():
    at = run()
    at.radio[0].set_value("suffix").run()
    assert not at.exception
    assert "words in this family" in texts(at)


def test_morphology_tab_supports_roots():
    at = run()
    at.radio[0].set_value("root").run()
    assert not at.exception
    assert not at.exception


# ---------------------------------------------------------------------------
# The weights tab
# ---------------------------------------------------------------------------

def test_weights_tab_requires_the_button():
    at = run()
    assert "Press **Apply weights**" in texts(at)


def test_weights_button_reranks():
    at = run()
    at.button(key="apply_weights").click().run()
    assert not at.exception
    assert "Applied:" in texts(at)


def _weights_table(at: AppTest):
    """The Weights tab's ranking table.

    AppTest flattens every tab into one element list, so at.dataframe[N] is
    positional: adding a tab shifts the indices and a test that hard-codes
    one silently reads a different table. This finds the table by the
    columns only the Weights tab has.
    """
    for frame in at.dataframe:
        columns = set(frame.value.columns)
        if "weighted_ipm" in columns:
            return frame
    raise AssertionError("the Weights table was not found")


def test_weights_change_the_ranking():
    """Moving the sliders has to change the order."""
    at = run()
    at.button(key="apply_weights").click().run()
    before = _weights_table(at).value["lemma"].to_list()[:20]

    # Weight the subtitles alone.
    at.slider(key="w_pushkin").set_value(0.0).run()
    at.slider(key="w_wiki").set_value(0.0).run()
    at.slider(key="w_pod").set_value(0.0).run()
    at.slider(key="w_subs").set_value(1.0).run()
    at.button(key="apply_weights").click().run()
    assert not at.exception
    after = _weights_table(at).value["lemma"].to_list()[:20]

    assert before != after, "the ranking did not change when the weights did"


def test_anki_flag_matches_the_word_list():
    """The flag must reflect data/anki_words.txt, whatever that file holds.

    The list is produced by anki_hooks.py and is gitignored, so it exists
    only on a machine where the hookup has been run. The contract is that
    the flag agrees with the file -- not that it is always empty.
    """
    from dashboard import data

    at = run()
    frame = at.dataframe[0].value

    marked = data.load_anki_words()
    if not marked:
        assert frame["in_anki"].sum() == 0
        return

    expected = set(frame.loc[frame["in_anki"], "lemma"])
    assert expected, "the word list is not empty but nothing is flagged"
    assert expected <= marked, "a flagged word is not in the word list"

# ---------------------------------------------------------------------------
# Click-to-select: a row click in the Explorer fills the Word tab
# ---------------------------------------------------------------------------

def test_clicking_a_row_fills_the_word_tab():
    """A row click in the Explorer has to reach the Word tab.

    The two tabs are in the same page, so they talk through session_state:
    the Explorer writes the selected lemma into "selected_word", and the
    Word tab copies it into its own input.
    """
    at = run()

    # Simulate the click the browser sends: the dataframe's widget state
    # gets a row index.
    at.session_state["explorer_table"] = {
        "selection": {"rows": [1], "columns": [], "cells": []}
    }
    at.run()

    # The Explorer should now name the selected word.
    text = texts(at)
    assert "selected" in text

    # And the Word tab's input should hold it.
    assert at.text_input(key="word_query").value != ""


def test_the_selected_word_reaches_the_word_tab():
    """The Word tab shows the details of the clicked word."""
    at = run()
    at.session_state["explorer_table"] = {
        "selection": {"rows": [0], "columns": [], "cells": []}
    }
    at.run()

    query = at.text_input(key="word_query").value
    assert query, "the word input was not filled from the selection"

    # The Word tab renders its insights for that word.
    text = texts(at)
    assert "Where the frequency comes from" in text


def test_no_selection_leaves_the_word_tab_empty():
    """With nothing selected the Word tab asks for a word."""
    at = run()
    assert at.text_input(key="word_query").value == ""
    assert "Type a Russian word" in texts(at)


# ---------------------------------------------------------------------------
# The Known tab: ticking a word has to survive a rerun
# ---------------------------------------------------------------------------

def _known_store(tmp_path, monkeypatch):
    """Point the store at a temporary database, so the test does not touch the
    real one."""
    from dashboard import known

    monkeypatch.setattr(known, "DB_PATH", tmp_path / "known.db")
    return known.KnownStore()


def test_ticking_a_word_persists(tmp_path, monkeypatch):
    """Ticking a word in the Known tab has to survive a rerun."""
    store = _known_store(tmp_path, monkeypatch)

    at = run()
    editor = at.get("data_editor")[0]
    lemmas = editor.value["lemma"].to_list()
    assert lemmas, "the Known editor is empty"

    at.session_state["known_editor"] = {
        "edited_rows": {0: {"known": True}, 1: {"known": True}},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run()
    assert not at.exception

    assert store.count() == 2
    assert set(store.all()) == {lemmas[0], lemmas[1]}

    # The tick has to show up in the Explorer table as well.
    at.run()
    explorer = at.dataframe[0].value
    marked = set(explorer.loc[explorer["known"], "lemma"])
    assert {lemmas[0], lemmas[1]} <= marked


def test_unticking_a_word_removes_it(tmp_path, monkeypatch):
    store = _known_store(tmp_path, monkeypatch)
    store.set(["вода", "дом"], known=True)

    at = run()
    at.session_state["known_editor"] = {
        "edited_rows": {},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run()

    # Tick everything the editor shows, then untick the first row.
    editor = at.get("data_editor")[0]
    lemmas = editor.value["lemma"].to_list()
    at.session_state["known_editor"] = {
        "edited_rows": {0: {"known": True}},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run()
    assert store.count() >= 1

    at.session_state["known_editor"] = {
        "edited_rows": {0: {"known": False}},
        "added_rows": [],
        "deleted_rows": [],
    }
    at.run()
    assert lemmas[0] not in store.all()
