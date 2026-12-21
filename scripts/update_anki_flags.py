"""Refresh the Anki-derived flags in the frequency table.

Two artefacts carry the Anki state:

* ``data/anki_words.txt`` -- the words found in the Anki collection. The
  dashboard reads this at render time, so it is the live source.
* ``assets/data.parquet`` -> ``in_anki`` -- a materialised copy for anyone
  querying the parquet directly (and for the API, which does not read the
  text file).

This script updates both from one collection, so they cannot drift apart.

Usage::

    uv run python scripts/update_anki_flags.py \\
        --collection /path/to/collection.anki21 --deck 'Lang::Russian::UltimateV2'

    uv run python scripts/update_anki_flags.py \\
        --collection /path/to/collection.anki21 --no-parquet

The collection may be an Anki 2.1 (``collection.anki2``) or a 2.1.50+
``collection.anki21`` file; the modern one is what a self-hosted sync server
keeps.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import polars as pl  # noqa: E402

from anki_hooks import words_from_collection, write_words  # noqa: E402

WORDS_PATH = PROJECT_DIR / "data" / "anki_words.txt"
TABLE_PATH = PROJECT_DIR / "assets" / "data.parquet"


def update_parquet(words: set[str], path: Path = TABLE_PATH) -> int:
    """Set ``in_anki`` from the word list. Returns the number of flagged rows."""
    frame = pl.read_parquet(path)
    if "in_anki" not in frame.columns:
        frame = frame.with_columns(pl.lit(False).alias("in_anki"))

    updated = frame.with_columns(
        pl.col("lemma").is_in(list(words)).alias("in_anki")
    )

    # Write through a temporary file so a crash cannot leave a half-written
    # parquet behind -- the dashboard reads this file directly.
    tmp = path.with_suffix(".parquet.tmp")
    updated.write_parquet(tmp)
    shutil.move(str(tmp), str(path))
    return updated.filter(pl.col("in_anki")).height


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Update the Anki flags in the frequency table"
    )
    parser.add_argument(
        "--collection",
        type=Path,
        required=True,
        help="path to collection.anki2 or collection.anki21",
    )
    parser.add_argument(
        "--deck", default=None,
        help="only take words from this deck (default: the whole collection)",
    )
    parser.add_argument(
        "--words-path", type=Path, default=WORDS_PATH,
        help=f"where to write the word list (default: {WORDS_PATH})",
    )
    parser.add_argument(
        "--table-path", type=Path, default=TABLE_PATH,
        help=f"the parquet to update (default: {TABLE_PATH})",
    )
    parser.add_argument(
        "--no-parquet", action="store_true",
        help="only update the word list, leave the parquet alone",
    )
    args = parser.parse_args()

    words = words_from_collection(args.collection, args.deck)
    write_words(words, args.words_path)
    print(f"{len(words):,} words -> {args.words_path}")

    if args.no_parquet:
        print("parquet not updated (--no-parquet)")
        return

    flagged = update_parquet(words, args.table_path)
    print(f"{flagged:,} rows flagged in_anki -> {args.table_path}")


if __name__ == "__main__":
    main()
