"""Refresh ``data/anki_words.txt`` from the live Anki deck.

The deck is the master copy. The whole list is rebuilt on every run, so added,
renamed and deleted words are all picked up. Words are read through
AnkiConnect, because the running Anki holds the collection file open.

Any failure exits non-zero and leaves the previous list in place.

Needs only the standard library::

    python3 scripts/sync_anki_words.py [--dry-run] [--force]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anki_hooks import (  # noqa: E402
    OUTPUT_PATH,
    WORD_FIELD,
    normalise,
    strip_html,
    write_words,
)

DECK = "Lang::Russian::UltimateV2"
CONTAINER = "ankihd"
URL = "http://127.0.0.1:8765/"
BATCH = 500


class SyncError(Exception):
    """The list could not be refreshed safely."""


def api_key() -> str:
    """The AnkiConnect key, from the environment or the container."""
    if key := os.environ.get("ANKICONNECT_KEY"):
        return key
    result = subprocess.run(
        ["docker", "exec", CONTAINER, "printenv", "ANKICONNECT_KEY"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise SyncError(f"cannot read the key from {CONTAINER}: {result.stderr.strip()}")
    return result.stdout.strip()


def call(action: str, key: str, **params):
    body = {"action": action, "version": 6, "key": key, "params": params}
    request = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    if payload.get("error"):
        raise SyncError(f"AnkiConnect {action}: {payload['error']}")
    return payload["result"]


def deck_words(key: str, deck: str) -> set[str]:
    """Every word in the deck, normalised like the frequency table."""
    ids = call("findNotes", key, query=f'deck:"{deck}"')
    words = set()
    for start in range(0, len(ids), BATCH):
        for note in call("notesInfo", key, notes=ids[start:start + BATCH]):
            field = note.get("fields", {}).get(WORD_FIELD)
            if field and (word := normalise(strip_html(field["value"]))):
                words.add(word)
    return words


def check(new: set[str], old: set[str], force: bool = False) -> None:
    """Refuse a list that looks like a failure rather than an edit."""
    if not new:
        raise SyncError("the deck returned no words; keeping the old list")
    if len(new) * 2 < len(old) and not force:
        raise SyncError(
            f"the deck shrank from {len(old)} to {len(new)} words; "
            "keeping the old list (use --force if this is right)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh the dashboard's Anki word list")
    parser.add_argument("--deck", default=DECK)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--dry-run", action="store_true", help="show changes, write nothing")
    parser.add_argument("--force", action="store_true", help="accept a much smaller list")
    args = parser.parse_args()

    old = set()
    if args.output.exists():
        old = set(args.output.read_text(encoding="utf-8").splitlines()) - {""}
    try:
        new = deck_words(api_key(), args.deck)
        check(new, old, args.force)
    except (SyncError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if new == old:
        print(f"no change: {len(new)} words")
        return 0
    for label, words in (("added", new - old), ("removed", old - new)):
        shown = ", ".join(sorted(words)[:20])
        print(f"{label} {len(words)}: {shown}{' ...' if len(words) > 20 else ''}")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    write_words(new, args.output)
    print(f"wrote {len(new)} words to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
