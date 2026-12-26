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

from dashboard import data  # noqa: E402

NO_ROWS = {"added_rows": [], "deleted_rows": []}

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def run() -> AppTest:
    """Load the app and return it in a clean state."""
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    if at.exception:
        raise AssertionError(f"app raised on load: {at.exception[0].message}")
    return at


def select_rows(at: AppTest, *rows: int) -> None:
    """Select Explorer rows, the way a click in the browser does."""
    at.session_state[at.session_state["_explorer_key"]] = {
        "selection": {"rows": list(rows), "columns": [], "cells": []}
    }
    at.run()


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
    size = len(app.dataframe[0].value)
    assert f"{size:,} words match" in text
    assert f"of {size:,} in the top 5,000 of at least one source" in text


def test_dataframe_has_the_expected_columns(app: AppTest):
    # The first dataframe is the explorer's.
    frame = app.dataframe[0].value
    for column in ["lemma", "pos", "rank", "ipm", "doc_freq", "syllables",
                   "gloss_en", "cognate", "in_anki"]:
        assert column in frame.columns, f"missing column: {column}"


def test_explorer_shows_every_matching_row(app: AppTest):
    """The whole list must be browsable, not just the first page."""
    frame = app.dataframe[0].value
    assert frame.shape[0] == data.load_browse().height


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def test_search_filter_narrows_the_result(app: AppTest):
    at = run()
    at.text_input(key="search").set_value("вода").run()
    assert not at.exception
    frame = at.dataframe[0].value
    assert frame.shape[0] < len(app.dataframe[0].value)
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
    everything = data.load_browse()["rank"]
    assert explorer["rank"].is_monotonic_increasing
    assert explorer["rank"].tolist() == everything.filter(everything >= 5000).to_list()
    # The Known tab lists the same words, from the same starting point.
    known = [d.value for d in at.dataframe if list(d.value.columns) == ["lemma", "known"]]
    assert known, "the Known table was not rendered"
    assert known[0]["lemma"].iloc[0] == explorer["lemma"].iloc[0]


def test_cognate_filter_narrows_the_result():
    at = run()
    at.multiselect(key="cognate_langs").set_value(["English"]).run()
    assert not at.exception
    frame = at.dataframe[0].value
    assert frame.shape[0] > 0
    # The cognate column names the languages; with English selected every
    # row must list "en".
    assert all("en" in str(value) for value in frame["cognate"])


def test_pos_filter_narrows_the_result():
    at = run()
    at.multiselect(key="pos").set_value(["noun"]).run()
    assert not at.exception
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

    marked = data.with_base_forms(data.load_anki_words())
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
    select_rows(at, 1)

    # The Explorer should now name the selected word.
    text = texts(at)
    assert "selected" in text

    # And the Word tab's input should hold it.
    assert at.text_input(key="word_query").value != ""


def test_the_selected_word_reaches_the_word_tab():
    """The Word tab shows the details of the clicked word."""
    at = run()
    select_rows(at, 0)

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


def test_marking_selected_rows(tmp_path, monkeypatch):
    """The Explorer buttons mark every selected word, and can undo it."""
    store = _known_store(tmp_path, monkeypatch)
    at = run()
    assert at.button(key="mark_known").disabled

    select_rows(at, 0, 2)
    lemmas = at.dataframe[0].value["lemma"]
    picked = {lemmas.iloc[0], lemmas.iloc[2]}
    at.button(key="mark_known").click().run()
    assert not at.exception
    assert store.all() == picked
    # Visible in the table straight away.
    table = at.dataframe[0].value
    assert set(table.loc[table["known"], "lemma"]) == picked

    select_rows(at, 0)
    at.button(key="mark_not_known").click().run()
    assert store.all() == {lemmas.iloc[2]}


def test_marking_does_not_slide_onto_the_next_word(tmp_path, monkeypatch):
    """Under "Not known" a marked row leaves the table; the selection must not
    move to the word that takes its place."""
    store = _known_store(tmp_path, monkeypatch)
    at = run()
    at.radio(key="known").set_value("Not known").run()
    first = at.dataframe[0].value["lemma"].iloc[0]
    select_rows(at, 0)
    at.button(key="mark_known").click().run()
    assert first not in set(at.dataframe[0].value["lemma"])
    assert at.button(key="mark_known").disabled
    assert store.all() == {first}


def test_changing_a_filter_clears_the_selection(tmp_path, monkeypatch):
    _known_store(tmp_path, monkeypatch)
    at = run()
    select_rows(at, 0)
    assert not at.button(key="mark_known").disabled
    at.number_input(key="min_rank").set_value(500).run()
    assert at.button(key="mark_known").disabled


def test_word_tab_toggle(tmp_path, monkeypatch):
    store = _known_store(tmp_path, monkeypatch)
    at = run()
    at.text_input(key="word_query").set_value("вода").run()
    assert at.toggle(key="word_known_вода").value is False
    at.toggle(key="word_known_вода").set_value(True).run()
    assert not at.exception
    assert store.all() == {"вода"}
    assert at.toggle(key="word_known_вода").value is True

    # A change made elsewhere has to show up in the toggle.
    store.set(["вода"], known=False)
    at.run()
    assert at.toggle(key="word_known_вода").value is False


def test_typing_a_word_overrides_the_selected_row(tmp_path, monkeypatch):
    _known_store(tmp_path, monkeypatch)
    at = run()
    select_rows(at, 0)
    at.text_input(key="word_query").set_value("вода").run()
    assert at.text_input(key="word_query").value == "вода"


def test_known_editor_saves_and_undoes(tmp_path, monkeypatch):
    """Streamlit drops an edit that is put back, rather than reporting it."""
    from dashboard import app

    store = _known_store(tmp_path, monkeypatch)
    store.set(["дом"], known=True)
    state = {}
    monkeypatch.setattr(app.st, "session_state", state)

    def report(rows):
        state["editor"] = {"edited_rows": rows, **NO_ROWS}
        app._save_known_edits("editor", ["вода", "лес", "дом"], [False, False, True])
        return store.all()

    assert report({0: {"known": True}}) == {"вода", "дом"}
    assert report({0: {"known": True}, 2: {"known": False}}) == {"вода"}
    assert report({2: {"known": False}}) == set()
    assert report({}) == {"дом"}


def test_known_editor_keeps_its_rows_while_ticking(tmp_path, monkeypatch):
    """The editor's rows change with the filters, not with every tick."""
    store = _known_store(tmp_path, monkeypatch)

    def editor(at):
        return [d.value for d in at.dataframe
                if list(d.value.columns) == ["lemma", "known"]][0]["lemma"].to_list()

    at = run()
    at.radio(key="known").set_value("Not known").run()
    before = editor(at)
    store.set([before[0]], known=True)
    at.run()
    assert editor(at) == before
    at.radio(key="known").set_value("All").run()
    at.radio(key="known").set_value("Not known").run()
    assert before[0] not in editor(at)
