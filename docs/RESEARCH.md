# Research notes

Background for two decisions: how the frequency score is weighted, and what
"Refold-like" actually means.

## What Refold does

Refold sells Anki decks (1k, 5k, "Ultimate"). Their decks are not generated
from a frequency list and thrown at the learner. From the Refold forum
(`forum.refoldlanguages.com`, Mycheze = co-founder):

> building (not generating) a deck is a pretty big undertaking. I can generate a
> deck in a few hours of work, but the quality is obviously lower than if a
> native speaker and learner work through it by hand… A native speaker needs to
> work through ~1200 words and sentences, correct anything that's unnatural,
> remove bad sentences/words and then record everything… it's still easily
> 15-20 hours of work for someone to do.

On the Portuguese 1k deck:

> it says the new 1k deck is based on the 5k frequency dictionary of
> Portuguese… But it's not the top 1k words in the deck, as the "obvious"
> cognates weren't included.

On why slice-of-life is recommended as an immersion domain (Ethan, founder):

> the core purpose of stage 2 is to achieve deep comprehension in one
> domain—slice of life (SoL) is simply a practical recommendation because it
> offers the highest overlap with high-frequency, everyday vocabulary.

### What this means for this project

1. **A frequency dictionary is the starting point, not the product.** The
   ranking here is the raw material for a deck; the curation step (rejecting
   obvious cognates, archaic words, bad example sentences) is the expensive
   part that Refold does by hand.
2. **The genre advice is about media choice, not deck construction.** Refold
   never tags subtitles by genre. Their corpora are flat.
3. **Example sentences matter as much as the word list.** A deck without
   natural sentences is much less useful, and this is where the subtitle
   corpus earns its keep.

## Subtitle corpora: what is and isn't available

### hermitdave's `ru_full.txt` (what this project already uses)

`https://github.com/hermitdave/FrequencyWords` — 1.4M surface forms aggregated
from the OpenSubtitles 2018 release. The generator
(`src/FrequencyListBuilder/Program.cs`) walks the subtitle XML and folds every
token into one flat `Dictionary<string, long>`. **No title, genre or type
metadata survives** — only the aggregate counts are published.

### The OPUS route (richer, but with its own limits)

OPUS publishes the same corpus with per-document structure:

```
https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/ru-tr.txt.zip
```

which unzips to:

- `OpenSubtitles.ru-tr.ru` — one Russian sentence per line (1.08 GB)
- `OpenSubtitles.ru-tr.ids` — `ru_doc_path \t tr_doc_path \t ru_line \t tr_line`

The doc path is `ru/<year>/<opensubtitles_movieid>/<fileid>.xml.gz`, so **26,151
documents with their release year** are recoverable, and each document's
sentences can be reconstructed.

What is *not* recoverable:

- **Titles and genres.** The path carries OpenSubtitles' own movieid, not an
  IMDb `tt` id. The IMDb suggestion API fuzzy-matches these numbers and
  returns wrong films, so it cannot be used to resolve them.
- **OpenSubtitles' own API and download pages are bot-walled** (Anubis
  challenge on `api.opensubtitles.org` and `www.opensubtitles.org`), and the
  per-year metadata dumps (`opensource_subtitles_ru_<year>.zip`) are 404.
- The `xml/` and `smt/` OPUS resources are *sentence alignments* and
  *statistical translation models* respectively — neither contains the text
  with titles attached.

Conclusion: **per-title genre tagging is not achievable** with reachable
sources. The per-*document* structure is, and that is worth having — not for
genre, but for mining real example sentences per word.

### Related: IMDb datasets

`https://datasets.imdbws.com/title.basics.tsv.gz` (232 MB) has `titleType`
(movie / tvSeries / tvEpisode) and `genres` keyed by IMDb `tt` id. It is the
right shape for tagging, but there is no IMDb id in the OPUS paths to join
against. Kept in mind for a future corpus that does carry IMDb ids.

## Weighting

The subtitle corpus is the only source of *spoken* dialogue. Wikipedia is
written encyclopedic prose and DetCorpus is literary prose — different
registers, different vocabulary. For a learner who wants conversational
Russian, subtitles should lead:

```
ipm = 0.15 * ipm_pushkin + 0.35 * ipm_wikipedia + 0.50 * ipm_opensub
```

Subtitles are noisy (translationese, mis-tagged files, OCR-ish artifacts), so
they do not get 100% of the weight — Wikipedia contributes the written
register and acts as a sanity check on words that only appear in sloppy
subtitles.

The weights live in `config.toml` so they can be retuned without touching the
pipeline.

## The Netflix lead, and what it means for Italian

There *is* a Netflix-derived frequency list family:
`https://huggingface.co/datasets/joshdavham/multilingual-frequency-lists`
— lemma frequency lists for **it, fr, es, pt, ja**, built from ~1 GB of
Netflix subtitles scraped per language and parsed with spaCy. AGPL-3.0.

So the "Netflix" memory is real for *those* languages, and it is a different
corpus from OpenSubtitles: Netflix subtitles are **original-language
subtitles for Netflix's own catalogue**, not user-translated subtitles of
Hollywood films. That is a genuinely better register for a learner, because
"American thoughts translated to Italian" is not how Italians speak.

**There is no Russian in that dataset** (nor in the Spanish/Portuguese one on
`spanishinput.com`, which is 96% Netflix). It cannot be extended to Russian
because the underlying Netflix subtitle scrape was not published.

Related and highly relevant: **SubIMDB** (Paetzold & Specia, CC-BY-4.0,
`https://zenodo.org/records/2552407`) — 38,102 subtitles of *family, comedy and
children* films and series, 225M words, with per-file IMDb IDs. It is
English-only, but it is the closest published analogue to "everyday spoken
language" and its authors show it beats SUBTLEXus on psycholinguistic
predictors.

### Why the Netflix approach cannot be replicated for Russian

The Netflix corpus is not distributable; the underlying scrape was never
published. What *is* reachable for Russian:

- OpenSubtitles via OPUS — user-translated subtitles (translationese).
- The OPUS `raw` release preserves the original OpenSubtitles XML, one file
  per film, with the **release year** in the path:
  `OpenSubtitles/raw/ru/<year>/<movieid>/<fileid>.xml`. 55,975 Russian files.
- Opening credits in the Russian dub often contain the title in CAPS, which
  is extractable — but matching it to IMDb's `title.akas` (RU) recovers only
  ~14% of files, because Russian dub titles vary wildly and many films were
  never given a Russian title in IMDb.

**Conclusion: per-title genre tagging is not achievable for Russian with
reachable sources.** OpenSubtitles' own API and download pages are bot-walled
(Anubis challenge), and the per-year metadata dumps are 404.

## What to do instead

Two things that *are* achievable, and that Refold's own frequency dictionary
also relies on:

1. **Boost the spoken corpus.** Done: subtitles now lead the blend at 0.50.

2. **Contextual diversity (CD).** The standard fix for the subtitle corpus's
   main flaw. A word appearing in 500 different films is more useful than one
   appearing 5,000 times in a single film. Adelman, Brown & Quesada (2006)
   introduced it for SUBTLEX; `spanishinput.com` uses it as its primary
   ranking criterion and reports that the resulting top-1000 covers ~78% of
   any given Netflix show.

   CD needs the number of *documents* a word appears in, not just its total
   count — and OPUS's Moses release makes that computable: the `.ids` file
   maps every line of the Russian text back to its source document path, so
   26,151 documents with their release year are recoverable.

   The squaring-root variant (`spanishinput.com`): count occurrences per
   document, take the square root, then sum across documents. A word
   appearing 16 times in one film scores 4; a word appearing 4 times in
   4 films also scores 4; 4 times in 4 films scores 8.


## The Russian With Max podcast

`https://www.russianwithmax.com` -- a Russian-language podcast for learners,
388 episodes, native and unscripted. Fetched through the site's WordPress
REST API (`/wp-json/wp/v2/posts`), which exposes every episode.

**The transcripts are paywalled.** The visible text per episode is a preview
of roughly 1,300 Cyrillic characters; the rest sits behind a paid
membership (`pmpro-has-access` on the page). The RSS feed carries the same
truncated preview. So this source contributes about 45k words of very
on-register native Russian rather than a full corpus -- still worth having
as a tie-breaker, but not a primary source.

The YouTube channel (`UCklUqFEcJqFnWKEBozw5p4g`) has the same episodes, and
YouTube's auto-captions would give the full transcript, but YouTube
bot-blocks both the innertube API and yt-dlp from this machine
("Sign in to confirm you're not a bot").

## What was tried and rejected

| Idea | Outcome |
|---|---|
| Genre-tagged subtitle corpus | Not possible. OpenSubtitles' API and download pages are bot-walled; the per-year metadata dumps are 404. The OPUS paths carry `year/movieid`, and the IMDb suggestion API fuzzy-matches those numbers to the wrong films. |
| Netflix-derived frequency list | Real for it/fr/es/pt/ja (`joshdavham/multilingual-frequency-lists` on HuggingFace, ~1 GB of Netflix subtitles, AGPL). No Russian -- the underlying scrape was never published. |
| SubIMDB | "Everyday spoken language", 38,102 subtitles with IMDb ids. English only. |
| Extracting film titles from Russian dub credits and matching to IMDb | Works mechanically (Russian dub titles are in CAPS) but only recovers ~14% of files, because Russian dub titles vary wildly and many films never got a Russian title in IMDb. |

## Weighting, final

```
ipm = 0.10 * pushkin + 0.25 * wikipedia + 0.50 * opensub + 0.15 * podcast
```

Subtitles lead: the only large source of spoken dialogue. The podcast is
next: native and unscripted, where subtitles are translationese. Wikipedia
supplies the written register and sanity-checks words that only appear in
sloppy subtitles. DetCorpus pulls in literary vocabulary Wikipedia
under-represents.

## Ranking

Frequency alone rewards words that are loud in one place. The default
ranking blends it with contextual diversity -- the number of distinct films a
word appears in -- so a word spread across 26,000 films outranks one shouted
5,000 times in a single film. See `config.toml` for the mode switch.
