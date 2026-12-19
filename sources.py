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
import zipfile
import shutil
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
    # The OPUS Moses release of OpenSubtitles v2018. Unlike hermitdave's
    # flat list, the ".ids" companion maps every sentence back to its source
    # document, which is what makes contextual diversity computable.
    "opus_moses": (
        "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/ru-tr.txt.zip"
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

    # The Moses release is a zip; fetch it and unpack the two files we need.
    opus_dir = out / "opus"
    opus_dir.mkdir(parents=True, exist_ok=True)
    ru_text = opus_dir / "OpenSubtitles.ru-tr.ru"
    ru_ids = opus_dir / "OpenSubtitles.ru-tr.ids"
    if force or not (ru_text.exists() and ru_ids.exists()):
        archive = download(SOURCES["opus_moses"], out / "opus_moses.zip", force)
        with zipfile.ZipFile(archive) as zf:
            for member in ("OpenSubtitles.ru-tr.ru", "OpenSubtitles.ru-tr.ids"):
                with zf.open(member) as src, (opus_dir / member).open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)
    paths["opus_text"] = ru_text
    paths["opus_ids"] = ru_ids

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


def parse_opus_ids(path: Path) -> list[str]:
    """Read the OPUS Moses ``.ids`` file and return the source document paths.

    Each line is ``ru_doc \t tr_doc \t ru_line \t tr_line``, one line per
    sentence in the parallel text. The document path is
    ``ru/<year>/<movieid>/<fileid>.xml.gz`` -- so the release year and the
    OpenSubtitles movie id are recoverable from it.

    The list is returned with one entry per sentence, in the same order as
    the corresponding text file, so the two can be zipped.
    """
    docs = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if not parts or not parts[0]:
                continue
            docs.append(parts[0])
    return docs


def iter_opus_docs(path: Path):
    """Yield the source document path for each sentence, streaming.

    The .ids file is 1.3 GB, so it is read line by line rather than loaded.
    """
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if parts and parts[0]:
                yield parts[0]


def parse_document_index(docs):
    """Collapse a per-sentence document list into (document, sentence count).

    Documents appear in runs, so a run-length collapse gives the number of
    sentences per document without re-reading the text. Yields as it goes so
    the caller never holds the full list.
    """
    current: str | None = None
    count = 0
    for doc in docs:
        if doc == current:
            count += 1
        else:
            if current is not None:
                yield current, count
            current = doc
            count = 1
    if current is not None:
        yield current, count


# ---------------------------------------------------------------------------
# Russian With Max podcast
# ---------------------------------------------------------------------------
#
# "Russian With Max" (russianwithmax.com) is a Russian-language podcast for
# learners, with 388 episodes. The WordPress REST API exposes every episode
# post; the visible transcript is a *preview* of roughly 1,300 Cyrillic
# characters per episode (the full transcript is behind a paid membership),
# but even the previews are native, unscripted conversational Russian -- a
# better register than translated subtitles.
#
# The preview is still worth having: 388 episodes x ~1,300 characters is
# around 230k words of natural spoken Russian.

RWM_API = "https://www.russianwithmax.com/wp-json/wp/v2/posts"
RWM_EPISODES = "https://www.russianwithmax.com/podcast/number-episodes-{lo}-{hi}/"

# The episode-number archive pages, each of which links to ~60 episodes.
RWM_RANGES = [
    ("001", "060"), ("061", "120"), ("121", "180"), ("181", "240"),
    ("241", "300"), ("301", "360"), ("361", "420"),
]

HTML_TAG = re.compile(r"<[^>]+>")
TIMESTAMP = re.compile(r"\[(\d{1,2}:\d{2})\]")
# Preview text is everything between the first and last timestamp marker.
MEMBERS_ONLY = re.compile(r"This content is for members only")


def fetch_rwm_episodes() -> list[dict]:
    """Fetch every episode of the podcast via the WordPress REST API.

    Returns a list of dicts with ``id``, ``url``, ``title`` and ``text``.
    The ``text`` is the publicly visible part of the transcript.
    """
    episodes: list[dict] = []
    page = 1
    while True:
        url = f"{RWM_API}?per_page=50&page={page}&_fields=id,link,title,content"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                batch = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 400:  # past the last page
                break
            raise
        if not batch:
            break

        for post in batch:
            html = post.get("content", {}).get("rendered", "")
            text = clean_rwm_html(html)
            if not text:
                continue
            episodes.append(
                {
                    "id": post["id"],
                    "url": post.get("link", ""),
                    "title": HTML_TAG.sub("", post.get("title", {}).get("rendered", "")),
                    "text": text,
                }
            )
        page += 1
    return episodes


def clean_rwm_html(html: str) -> str:
    """Strip the WordPress post markup down to the visible transcript text.

    Keeps the timestamp markers, drops the paywall notice, and removes the
    navigation chrome (audio-player markup, tabs, styles) that surrounds the
    actual transcript.
    """
    # Drop style and script blocks wholesale -- they are large and contain no
    # transcript text.
    html = re.sub(r"<style[^>]*>.*?</style>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.S | re.I)
    # Drop the paywall notice.
    html = MEMBERS_ONLY.sub(" ", html)
    # Paragraph and line breaks become spaces.
    html = re.sub(r"<br\s*/?>", " ", html, flags=re.I)
    html = re.sub(r"</p>", " ", html, flags=re.I)
    html = HTML_TAG.sub(" ", html)
    html = html.replace("&nbsp;", " ").replace("&amp;", "&")
    html = html.replace("&#8217;", "'").replace("&#8220;", '"').replace("&#8221;", '"')
    html = html.replace("&#8211;", "-").replace("&#8212;", "-")

    # Keep only the runs between the first and last timestamp marker: that
    # is the transcript preview, without the trailing site furniture.
    marks = list(TIMESTAMP.finditer(html))
    if marks:
        html = html[marks[0].start() : marks[-1].end()]
    return " ".join(html.split())


def parse_rwm_transcripts(episodes: list[dict]) -> list[tuple[str, int]]:
    """Return (word, count) pairs across all episode transcripts.

    Timestamps are dropped so they do not become tokens; the text is split
    on whitespace and punctuation.
    """
    counts: dict[str, int] = {}
    for episode in episodes:
        text = TIMESTAMP.sub(" ", episode["text"])
        for token in re.split(r"[^\wЀ-ӿ'-]+", text, flags=re.UNICODE):
            token = token.strip("'-")
            if not token:
                continue
            counts[token] = counts.get(token, 0) + 1
    return list(counts.items())
