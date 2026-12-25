"""Mark the words already in the user's Anki collection.

The dashboard's ``in_anki`` column reads ``data/anki_words.txt`` rather
than the Anki database directly, so the dashboard does not need Anki
running and the Anki file is never locked.

The word list is produced by ``anki_hooks.py``, which reads the collection
the same way the user's ``anki-query`` project does. That hookup is
deliberately separate: the collection lives at a different path on each
machine, and the dashboard should work without it.

Usage::

    uv run python anki_hooks.py --collection ~/Library/Application\\ Support/Anki2/Profile\\ 1/collection.anki2
    uv run python anki_hooks.py --collection /path/to/collection.anki2 --deck Russian
"""

from __future__ import annotations

import argparse
import sqlite3
import unicodedata
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = PROJECT_DIR / "data" / "anki_words.txt"

# Anki decks store their name in `decks`. The notes table links to a deck
# through `cards` -> `cards.nid` -> `notes.id`.
DECK_SQL = """
SELECT DISTINCT flds
FROM notes n
JOIN cards c ON c.nid = n.id
JOIN decks d ON d.id = c.did
WHERE d.name = ?
"""

# The field holding the Russian word. Refold-style decks and the user's own
# deck both put it in a field called "Word"; fall back to the first field
# if that is absent.
WORD_FIELD = "Word"

# Anki stores nested deck names with a unit separator; the GUI shows "::".
# The database keeps the raw separator, so a deck named "Lang::Russian" is
# stored as "Lang\x1fRussian".
DECK_SEPARATOR = "\x1f"

# Combining grave (secondary stress) and acute (primary stress).
STRESS_MARKS = {"\u0300", "\u0301"}


def strip_html(text: str) -> str:
    """Remove the HTML Anki stores in note fields."""
    import html
    import re

    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


def normalise(word: str) -> str:
    """Normalise a word to the form the frequency table uses.

    Anki decks often store the word with a stress mark or in upper case;
    the frequency table's lemmas are lower-case and unaccented.

    Only stress marks are removed. ``й`` and ``ё`` also decompose into a
    letter plus a combining mark, but they are letters in their own right and
    the table keeps them, so stripping every mark would break those words.
    """
    decomposed = unicodedata.normalize("NFD", word.strip().lower())
    return unicodedata.normalize(
        "NFC", "".join(ch for ch in decomposed if ch not in STRESS_MARKS)
    )


def _deck_names(connection: sqlite3.Connection) -> dict[int, str]:
    """Deck id -> display name, with the raw separator turned into "::"."""
    cursor = connection.cursor()
    cursor.execute("SELECT id, name FROM decks")
    return {
        did: name.replace(DECK_SEPARATOR, "::")
        for did, name in cursor.fetchall()
    }


def _field_names(connection: sqlite3.Connection) -> dict[int, list[str]]:
    """Note type id -> field names, in the order the values appear in `flds`.

    `notes.flds` stores the fields joined by a unit separator, so the index of
    a field within a note is its position in this list -- which is the `ord`
    column, not the row order.
    """
    cursor = connection.cursor()
    cursor.execute("SELECT ntid, ord, name FROM fields")
    fields: dict[int, list[tuple[int, str]]] = {}
    for ntid, ord_, name in cursor.fetchall():
        fields.setdefault(ntid, []).append((ord_, name))
    return {
        ntid: [name for _, name in sorted(entries, key=lambda e: e[0])]
        for ntid, entries in fields.items()
    }


def words_from_collection(
    collection: Path, deck: str | None = None
) -> set[str]:
    """The Russian words present in the collection, or in one deck."""
    if not collection.exists():
        raise FileNotFoundError(collection)

    connection = sqlite3.connect(f"file:{collection}?mode=ro", uri=True)
    try:
        cursor = connection.cursor()

        fields = _field_names(connection)
        decks = _deck_names(connection)

        if deck:
            target = {did for did, name in decks.items() if name == deck}
            if not target:
                raise ValueError(f"no deck named {deck!r}")
            placeholders = ",".join("?" * len(target))
            query = f"""
            SELECT n.flds, n.mid
            FROM notes n
            JOIN cards c ON c.nid = n.id
            WHERE c.did IN ({placeholders})
            """
            params = list(target)
        else:
            query = "SELECT flds, mid FROM notes"
            params = []

        cursor.execute(query, params)
        rows = cursor.fetchall()
    finally:
        connection.close()

    words: set[str] = set()
    for flds, mid in rows:
        values = flds.split("\x1f")
        field_names = fields.get(mid, [])
        word = None
        if WORD_FIELD in field_names:
            word = values[field_names.index(WORD_FIELD)]
        elif values:
            word = values[0]
        if not word:
            continue
        cleaned = normalise(strip_html(word))
        if cleaned:
            words.add(cleaned)

    return words


def write_words(words: set[str], path: Path = OUTPUT_PATH) -> Path:
    """Write the word list for the dashboard to read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace the file in one step, so the dashboard never reads half a list.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(sorted(words)) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the Russian words in an Anki collection"
    )
    parser.add_argument(
        "--collection",
        type=Path,
        required=True,
        help="path to collection.anki2",
    )
    parser.add_argument(
        "--deck", default=None,
        help="only take words from this deck (default: the whole collection)",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_PATH,
        help=f"where to write the list (default: {OUTPUT_PATH})",
    )
    args = parser.parse_args()

    words = words_from_collection(args.collection, args.deck)
    path = write_words(words, args.output)
    print(f"{len(words):,} words written to {path}")


if __name__ == "__main__":
    main()
