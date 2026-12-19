"""Source download + parsing for the Russian frequency dictionary.

Every raw source is fetched from a stable public URL and cached under
``data/raw/``. Re-running is idempotent: a source that already exists on disk
is not re-downloaded unless ``--force`` is passed.

Sources
-------
pushkin    DetCorpus children's-literature frequency list (CC0)
           50k lemmas, Mystem-lemmatised, with ipm (per-million) values.
wikipedia  Russian Wikipedia word frequency (MIT)
           2M surface forms from the 2022-08-29 ruwiki dump.
opensub    OpenSubtitles 2018 frequency list (CC-BY-SA-4.0)
           1.4M surface forms -- the largest corpus, but subtitles.
wiktionary Wiktionary "Russian Frequency lists" appendix (CC-BY-SA-4.0)
           Ranked lemmas 1..5000 with a part-of-speech label.
"""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

SOURCES = {
    "pushkin": (
        "https://raw.githubusercontent.com/Digital-Pushkin-Lab/"
        "Russian-Word-Frequency-Lists-for-Children/master/"
        "wordlist_detcorpus_50000.csv"
    ),
    "wikipedia": (
        "https://raw.githubusercontent.com/IlyaSemenov/wikipedia-word-frequency/"
        "master/results/ruwiki-2022-08-29.txt"
    ),
    "opensub": (
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/"
        "content/2018/ru/ru_full.txt"
    ),
    "wiktionary": (
        "https://en.wiktionary.org/w/api.php?action=parse&page={page}"
        "&format=json&prop=wikitext"
    ),
    "kaikki": (
        "https://kaikki.org/dictionary/Russian/words/"
        "kaikki.org-dictionary-Russian-words.jsonl"
    ),
}

USER_AGENT = "RusFreqDict/0.1 (https://github.com/Alex23rodriguez/RusFreqDict)"

WIKTIONARY_PAGES = [
    "Appendix:Russian Frequency lists/1-1000",
    "Appendix:Russian Frequency lists/1001-2000",
    "Appendix:Russian Frequency lists/2001-3000",
    "Appendix:Russian Frequency lists/3001-4000",
    "Appendix:Russian Frequency lists/4001-5000",
]

# {{m|tr=-|ru|собака}} -> собака
M_TEMPLATE = re.compile(r"\{\{m\|[^}]*?\|ru\|([^}|]+)")
# [[собака]] -> собака
WIKI_LINK = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")

# The appendix has six POS columns after the rank column.
POS_COLUMNS = ["noun", "verb", "adjective", "adverb", "numeral", "other"]


def raw_dir() -> Path:
    return Path(__file__).resolve().parent / "data" / "raw"


def is_russian_word(word: str) -> bool:
    """True when the token contains at least one Cyrillic letter.

    Rejects the Latin-script noise (``c``, ``a``) that creeps into subtitle
    corpora and rejects pure punctuation/numbers.
    """
    return any("CYRILLIC" in unicodedata.name(ch, "") for ch in word)


def download(url: str, dest: Path, force: bool = False) -> Path:
    """Fetch ``url`` to ``dest`` unless it is already there."""
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = response.read()
    dest.write_bytes(payload)
    return dest


def fetch_all(force: bool = False) -> dict[str, Path]:
    """Download every source, returning the path of each cached file."""
    out = raw_dir()
    paths: dict[str, Path] = {}

    paths["pushkin"] = download(SOURCES["pushkin"], out / "pushkin.csv", force)
    paths["wikipedia"] = download(SOURCES["wikipedia"], out / "wikipedia.txt", force)
    paths["opensub"] = download(SOURCES["opensub"], out / "opensub.txt", force)
    paths["kaikki"] = download(SOURCES["kaikki"], out / "kaikki.jsonl", force)

    wikt_path = out / "wiktionary.txt"
    if force or not wikt_path.exists():
        chunks = []
        for page in WIKTIONARY_PAGES:
            url = SOURCES["wiktionary"].format(page=urllib.parse.quote(page))
            request = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
            chunks.append(data["parse"]["wikitext"]["*"])
        wikt_path.write_text("\n".join(chunks), encoding="utf-8")
    paths["wiktionary"] = wikt_path

    return paths


def parse_pushkin(path: Path) -> list[dict]:
    """Parse the DetCorpus CSV: lemma, abs_frequency, ipm.

    The upstream file has one Latin-script entry -- a stray ``c`` at rank 2,
    presumably a Cyrillic-to-Latin transliteration slip in the original
    corpus -- so non-Russian lemmas are dropped here.
    """
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            lemma = (row.get("lemma") or "").strip()
            if not lemma or not is_russian_word(lemma):
                continue
            try:
                rows.append(
                    {
                        "lemma": lemma,
                        "abs_frequency": int(row["abs_frequency"]),
                        "ipm": float(row["ipm"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    return rows


def parse_surface_counts(path: Path) -> list[tuple[str, int]]:
    """Parse a ``word count`` frequency file (Wikipedia / OpenSubtitles)."""
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                out.append((parts[0], int(parts[1])))
            except ValueError:
                continue
    return out


def parse_wiktionary(path: Path) -> list[dict]:
    """Parse the Wiktionary appendix tables into (rank, lemma, pos) rows.

    Each table row looks like::

        |9
        |
        |
        |{{m|tr=-|ru|быть}}
        |

    with the columns being noun/verb/adjective/adverb/numeral/other. The
    first page (ranks 1-1000) spells each lemma as an ``{{m}}`` template;
    the later pages use a plain ``[[wikilink]]`` instead. Both are handled.

    A row can hold more than one lemma (a word that is both a noun and a
    verb appears in two columns), so every (rank, lemma, pos) triple is kept.
    """
    text = path.read_text(encoding="utf-8")
    rows: list[dict] = []

    for chunk in text.split("|-\n"):
        lines = [ln.strip() for ln in chunk.split("\n")]
        if not lines:
            continue
        # Rows start with the rank, written as a leading-pipe cell.
        rank_cell = lines[0].lstrip("|").strip()
        if not rank_cell.isdigit():
            continue
        rank = int(rank_cell)
        for pos, cell in zip(POS_COLUMNS, lines[1:]):
            for lemma in M_TEMPLATE.findall(cell) or WIKI_LINK.findall(cell):
                lemma = lemma.strip()
                if lemma:
                    rows.append({"rank": rank, "lemma": lemma, "pos": pos})
    return rows


if __name__ == "__main__":  # pragma: no cover - manual helper
    paths = fetch_all(force="--force" in __import__("sys").argv)
    for name, path in paths.items():
        print(f"{name}: {path} ({path.stat().st_size:,} bytes)")
