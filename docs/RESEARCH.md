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
