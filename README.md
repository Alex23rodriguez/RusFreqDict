# RusFreqDict

Russian word frequency dictionary for prioritising what to study.

The idea: when you're deciding whether a word is worth adding to your vocabulary
deck, the single most useful signal is **how common that word actually is**.
This project merges several Russian corpora into one table, lemmatises it so
inflected forms roll up onto a single dictionary form, and serves lookups
through a small FastAPI app.

Sister project: [EusFreqDict](https://github.com/Alex23rodriguez/EusFreqDict)
(the Basque equivalent). The API and the parquet schema are deliberately the
same shape so the two are interchangeable.

## Quick start

```sh
uv sync
uv run python build.py             # downloads sources, builds assets/data.parquet
uv run streamlit run dashboard/app.py   # the dashboard on :8501
uv run python main.py              # the lookup API on :8000
```

Then open <http://127.0.0.1:8501> for the dashboard, or
<http://127.0.0.1:8000> for the lookup page. Both resolve inflected
forms — `делаю`, `делал` and `делать` all find `делать`.

## The dashboard

Five tabs, built with Streamlit.

**Explorer** — every word in the top 5,000 of at least one source (the four
corpora and the Wiktionary list), filterable by part of speech, cognate
language, starting rank, syllable count, how many films the word appears in, and whether it
is already in Anki. Sortable by any column. The cognate column names the
languages (`en de`, `en es fr de it`).

**Word** — everything known about one word: frequency and spread, a breakdown
of which corpus its frequency comes from, cognates, etymology and root, the
derivation (`вода` = `водить` + `-а`), related words, and example sentences.

**Morphology** — suffix, prefix and root families. The `-ся` suffix alone
covers 2,208 words; pick a family and see its members ranked by frequency.

**Weights** — sliders for the four corpus weights plus a contextual-diversity
weight, applied on button press rather than on every movement of a slider.
Re-ranking the full table takes about 240 ms.

The etymological data — cognates, roots, derivations, related words and
example sentences — comes from the Wiktionary etymology templates in the
Kaikki extract. Over the top 20,000: 3,133 words have a cognate (167
English, 74 German, 14 French, 8 Italian, 3 Spanish), 8,882 have an
explicit derivation, and 6,417 have example sentences.

### Password

`main.py` asks for a password on everything that comes in from the internet, the
dashboard and `/api` alike. Set `APP_PASSWORD` in the deployment settings; any user
name works. Without it the dashboard stays closed. A browser stays logged in for 90
days, and changing the password logs every browser out.

Services on the same server, such as LyricsLangLearn, read `/api` over the internal
network without a password. See `auth.py`.

### Marking words as known

"Known" is your own checklist, separate from what is in Anki. Change it in:

- **Explorer**: select one or more rows, then use the buttons above the table.
- **Word**: the switch under the word.
- **Known**: tick words off one by one, 300 at a time.

Every change is saved at once in `data/known_words.db`, which is gitignored
and must be on persistent storage when deployed.

### Marking what is already in Anki

The dashboard reads `data/anki_words.txt` rather than the Anki database, so
Anki does not need to be running. Populate it with:

```sh
uv run python anki_hooks.py --collection /path/to/collection.anki2 --deck Russian
```

The words are read out of the note fields, so HTML is stripped and case and
stress marks are normalised. The file is gitignored.

On the server this happens by itself. `scripts/sync_anki_words.py` reads the
live deck from the `ankihd` container (see the AnkiServer repo) and rewrites the
list if it changed; a systemd user timer runs it every 6 hours. Run it by hand
after changing the deck:

```sh
python3 scripts/sync_anki_words.py
```

It is one-way, deck to dashboard. If Anki is unreachable, returns no words or
returns less than half the previous list, it exits with an error and keeps the
old list (`--force` skips the last check). The dashboard rereads the file
within a minute.

To install the timer:

```sh
cp systemd/anki-words.* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now anki-words.timer
journalctl --user -u anki-words      # what it did
```

## Data sources

| Source | What it gives | Size | Licence |
|---|---|---|---|
| [DetCorpus / Pushkin Lab](https://github.com/Digital-Pushkin-Lab/Russian-Word-Frequency-Lists-for-Children) | 50k lemmas from Russian literature for children, with per-million frequency | 1.1 MB | CC0 |
| [Russian Wikipedia word frequency](https://github.com/IlyaSemenov/wikipedia-word-frequency) | 2M surface forms from the 2022-08-29 ruwiki dump | 43 MB | MIT |
| [OpenSubtitles 2018](https://github.com/hermitdave/FrequencyWords) | 1.4M surface forms from subtitles — the largest corpus | 29 MB | CC-BY-SA-4.0 |
| [Wiktionary frequency appendix](https://en.wiktionary.org/wiki/Appendix:Russian_Frequency_lists) | Ranked lemmas 1–5000 with a part-of-speech label | 200 KB | CC-BY-SA-4.0 |
| [Kaikki Wiktionary extract](https://kaikki.org/dictionary/Russian/) | Part of speech, English glosses, IPA, pronunciation audio | 948 MB | CC-BY-SA-4.0 |

Raw downloads are cached in `data/raw/` (gitignored) and re-used on rebuilds.
Pass `--force` to `build.py` to refetch everything. The expensive intermediate
steps (lemmatising 3.4M surface forms, parsing the 950 MB Wiktionary extract)
are cached in `data/cache/`, so a rebuild after a source change takes minutes
rather than re-doing the whole pipeline.

### How the score is blended

Each corpus is normalised to items-per-million, then combined. The weights
live in `config.toml` so they can be retuned without touching the pipeline:

```
ipm = 0.10 * ipm_pushkin + 0.25 * ipm_wikipedia + 0.50 * ipm_opensub + 0.15 * ipm_podcast
```

Subtitles lead because this project targets **conversational** Russian, and
subtitles are the only large source of spoken dialogue. The podcast comes
next: it is native and unscripted, where subtitles are translationese.
Wikipedia is written encyclopedic prose and DetCorpus is literary prose —
different registers, different vocabulary. Subtitles are also noisy, so they
don't take the whole weight: Wikipedia contributes the written register and
sanity-checks words that only show up in sloppy subtitles.

See `docs/RESEARCH.md` for the reasoning and for how this compares to
Refold's deck-building method.

### Contextual diversity

Frequency alone is a poor proxy for usefulness. A character name shouted
5,000 times in one film outranks a word used across 500 different ones.

**Contextual diversity** (Adelman, Brown & Quesada 2006) is the number of
*distinct films* a word appears in. The OPUS release of OpenSubtitles ships a
`.ids` companion that maps every subtitle sentence back to its source
document, so the 26,151 Russian films are recoverable and the measure is
computable. `spanishinput.com` uses it as its primary ranking criterion.

The ranking itself is configurable in `config.toml`:

| `ranking` | Effect |
|---|---|
| `frequency` | Rank purely by blended per-million frequency |
| `cd` | Rank purely by contextual diversity |
| `blend` | Average of the two ranks (default) |

`freq` is that score rescaled so the most common lemma is `1.0` — it's the
convenient number for ranking candidates in a deck.

### Part of speech

The part of speech comes from pymorphy3, which correctly identifies the
closed-class function words (prepositions, conjunctions, particles) that the
Wiktionary frequency appendix lumps into a single "other" column. Where
pymorphy's parse is genuinely ambiguous -- `мочь` ("to be able to") ties
between noun and infinitive -- the curated Wiktionary part of speech breaks
the tie.

### Lemmatisation

The Wikipedia, OpenSubtitles and podcast counts are surface forms, so `делаю`, `делал`
and `делать` would each be a separate row. All three are lemmatised with
[pymorphy3](https://github.com/no-plagiarism/pymorphy3) (~12k words/s) so all
inflections collapse onto one dictionary form before merging. The Pushkin and
Wiktionary lists are already lemmas.

See [docs/PODCAST_TRANSCRIPTS.md](docs/PODCAST_TRANSCRIPTS.md) for the plan to use
full podcast transcripts.

## Schema

`assets/data.parquet`:

| Column | Meaning |
|---|---|
| `lemma` | Dictionary form, no stress marks |
| `pos` | `noun`, `verb`, `adjective`, `adverb`, `numeral`, `pronoun`, `preposition`, `conjunction`, `particle`, `determiner`, `proper_noun`, ... |
| `freq` | Blended frequency, 0–1, higher = more common |
| `ipm` | Blended items per million |
| `log` | `log10(ipm)` |
| `rank` | Position in the blended ranking (1 = most common) |
| `doc_freq` | Number of distinct films the word appears in |
| `cd_score` | Contextual-diversity score (occurrences per film, square-root weighted) |
| `cd_rank` | Position when ranked by contextual diversity alone |
| `amount` | Raw occurrence count in Wikipedia + OpenSubtitles |
| `amount_pushkin` | Raw occurrence count in the DetCorpus children's corpus |
| `freq_pushkin` | Per-million frequency in the DetCorpus children's corpus |
| `freq_wikipedia` | Count in Russian Wikipedia |
| `freq_opensub` | Count in OpenSubtitles |
| `freq_podcast` | Count in the Russian With Max podcast |
| `ipm_pushkin` | Per-million rate in the DetCorpus children's corpus |
| `ipm_wikipedia` | Per-million rate in Russian Wikipedia |
| `ipm_opensub` | Per-million rate in OpenSubtitles |
| `ipm_podcast` | Per-million rate in the Russian With Max podcast |
| `rank_wiktionary` | Rank in the Wiktionary top-5000 appendix, if present |
| `pos_wiktionary` | Part of speech from that appendix, if present |
| `gloss_en` | English gloss from Wiktionary |
| `ipa` | Pronunciation |
| `audio` | Wikimedia Commons audio file name |
| `syllables` | Vowel count |
| `length` | Character count |
| `is_function_word` | True for prepositions, conjunctions, particles |
| `is_cognate` | True if the word has a cognate in English, Spanish, French, German or Italian |
| `cognate_en` … `cognate_it` | Per-language flags, same five languages |
| `in_anki` | True if the word is already in your Anki deck |

The four `ipm_*` columns are the per-corpus rates the blend is built from.
The dashboard weights these rather than the raw counts, because the corpora
are wildly different sizes — the podcast transcript has a few thousand tokens
against OpenSubtitles' hundreds of millions.

`assets/enrichment.parquet` holds the detailed etymological data, keyed by
lemma: the cognates themselves, the reconstructed root, the derivation, the
related words, and the example sentences. It is a separate file because the
list-valued columns add ~50 MB per million rows, which was enough to OOM the
build on an 8 GB machine — and the enrichment only covers the top slice
anyway.

## API

```
GET /api/freq?words=вода дом     # frequency of specific words
GET /api/top?limit=50             # most common words
GET /api/top?pos=verb             # most common words of one part of speech
GET /api/search?q=дом             # lemmas containing a substring
GET /api/deck?limit=100           # study-ordered list (skips function words)
GET /api/cd?limit=50               # ranked by contextual diversity
GET /api/cd?min_docs=100           # only words in 100+ distinct films
GET /                              # HTML lookup page
```

`/api/freq` and `/api/search` accept inflected forms: `делаю` resolves to the
`делать` entry, because the table is keyed on dictionary forms and the API
lemmatises the query before matching.

Example response:

```json
[
  {
    "lemma": "вода",
    "pos": "noun",
    "freq": 0.982,
    "ipm": 14233.5,
    "rank": 1,
    "gloss_en": "water",
    "ipa": "[vɐˈda]",
    "syllables": 2,
    "is_function_word": false
  }
]
```

## Compared to Refold

Refold's decks are frequency-dictionary-based but then **human-curated**: a
native speaker works through ~1200 words and sentences, fixes unnatural
phrasing, removes bad entries, and records audio — 15-20 hours per deck.

The ranking here is the raw material for such a deck, not a finished one. It
stops at frequency + part of speech + gloss + IPA; the expensive step
(culling the awkward words, writing natural example sentences, recording
audio) is still a human job.

## Tests

```sh
uv run pytest
```

The API tests need `assets/data.parquet` to exist; without it they skip rather
than fail.

## Layout

```
build.py            pipeline: fetch -> lemmatise -> merge -> enrich -> parquet
sources.py          source URLs, download and parse helpers
run.py              FastAPI app
config.toml         corpus blending weights
docs/RESEARCH.md    research notes: weighting rationale, Refold comparison
templates/index.html  lookup page
tests/              pytest suite
data/raw/           cached source downloads (gitignored)
data/cache/         intermediate build caches (gitignored)
assets/data.parquet  the built table
```
