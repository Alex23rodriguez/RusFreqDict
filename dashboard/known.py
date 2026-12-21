"""Persistent store for the words the user marks as "known".

The dashboard lets the user tick a word off as they learn it. That state has
to outlive the browser session and the container, so it lives in a small
SQLite database next to the other local state.

Why SQLite and not a parquet column:

* a parquet rewrite is 31 MB for one bit of information, and the dashboard
  reads the table on every rerun;
* the word list is small and changes often, so it wants to be cheap to
  append to and cheap to read;
* SQLite gives atomic writes, so a crash mid-save cannot corrupt the file.

The store is keyed by lemma. Anki's "known" state and the user's "known" state
are different things and are kept in different places: Anki's comes from the
collection (see ``anki_hooks.py``), this one is the user's own progress.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_DIR / "data" / "known_words.db"

# Overridable so tests (and a deployment with a mounted volume) can point the
# store somewhere else without changing every call site.
DB_PATH = DEFAULT_DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS known (
    lemma TEXT PRIMARY KEY,
    marked_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


class KnownStore:
    """The set of lemmas the user has marked as known."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else Path(DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def all(self) -> set[str]:
        """Every lemma marked as known."""
        with self._connect() as connection:
            rows = connection.execute("SELECT lemma FROM known").fetchall()
        return {row[0] for row in rows}

    def set(self, lemmas: list[str], known: bool) -> int:
        """Mark the given lemmas known or unknown. Returns the number changed."""
        if not lemmas:
            return 0
        with self._connect() as connection:
            if known:
                connection.executemany(
                    "INSERT OR IGNORE INTO known (lemma) VALUES (?)",
                    [(lemma,) for lemma in lemmas],
                )
            else:
                connection.executemany(
                    "DELETE FROM known WHERE lemma = ?",
                    [(lemma,) for lemma in lemmas],
                )
        return len(lemmas)

    def toggle(self, lemmas: list[str]) -> int:
        """Flip the known state of the given lemmas. Returns the number changed."""
        if not lemmas:
            return 0
        with self._connect() as connection:
            for lemma in lemmas:
                row = connection.execute(
                    "SELECT 1 FROM known WHERE lemma = ?", (lemma,)
                ).fetchone()
                if row:
                    connection.execute("DELETE FROM known WHERE lemma = ?", (lemma,))
                else:
                    connection.execute(
                        "INSERT OR IGNORE INTO known (lemma) VALUES (?)", (lemma,)
                    )
        return len(lemmas)

    def count(self) -> int:
        """How many words are marked as known."""
        with self._connect() as connection:
            return connection.execute("SELECT COUNT(*) FROM known").fetchone()[0]
