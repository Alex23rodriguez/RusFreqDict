# Plan: full podcast transcripts

Status: **not started** (written 2026-12-26). Waiting for sample PDFs.

## Goal

Use the full Russian With Max transcripts instead of the public previews, so
the podcast source is large enough to deserve its weight in the ranking.

## Where things stand

- Russian With Max is the only podcast source. `sources.fetch_rwm_episodes()`
  reads all episodes from the site's public API, but only a preview of about
  1,300 characters each is visible. The rest is for members.
- That gives 54,771 words in total, with 15% of the score (`config.toml`). A
  dozen uses can move a mid-frequency word by more than 1,000 places. The
  host's stock phrases show too: `приветствовать` has 88 uses.
- Podcast word forms are already merged into dictionary forms, both in
  `build.py` and in the current table (commit `bfdf027`).

## Rules

The user has lifetime membership. The site advertises full transcripts for
330+ episodes and most YouTube videos, with PDF downloads for members.

- **The user downloads the files.** The site's `robots.txt` blocks Anthropic's
  crawlers by name, so Claude must not log in or crawl the members' area.
  Never ask for the password or cookies.
- **Transcripts stay on this machine.** The terms (`/tos/`) allow use "for your
  own learning" and forbid redistribution. Keep the files in `data/raw/rwm/`,
  which git ignores. Only word counts may be committed or pushed.
- Count with a local script. Don't paste transcript text into a chat, a test
  or a commit. Tests should use made-up text.

## Steps

1. **Samples (user).** Put 3-5 PDFs in `data/raw/rwm/`, a mix of old and new
   episodes, with the episode number in each filename. A `.zip` is fine too.
2. **Extract the text.** No PDF tool is installed yet (no `pdftotext`, no
   Python package), so choose one. Check that Cyrillic, `ё`, stress marks and
   words hyphenated across lines come out right. Leave out vocabulary lists,
   page headers, timestamps and speaker names.
3. **Report the size.** Words per full episode against its preview, and an
   estimate for all episodes. The user then decides whether to download the
   rest.
4. **Import.** Match files to episodes by number. Use the full transcript
   *in place of* that episode's preview, so nothing is counted twice. Episodes
   without a file keep their preview. Lemmatise with
   `build.lemmatise_surface_counts`, which also applies `SPELLINGS`.
5. **Record spread.** Count how many episodes each word appears in, as well as
   its total uses. That shows which words are only the host's habits.
6. **Choose the weight.** Compare 5%, 10% and 15%. It is still one host talking
   to learners, so more text does not remove that bias.
7. **Compare, then ask.** Write the new table to a temporary path and show the
   rank changes, the effect on deck words and on the dashboard list. Replace
   `assets/data.parquet` only after the user agrees.

## Watch out for

- **Don't run the full `build.py` on this server without a memory limit.** It
  has 8 GB of RAM, no swap, and runs live services. Update only the podcast
  columns, then score with `build.blend` and `build.rank_words`, as
  `scripts/merge_podcast_forms.py` does. That script itself can't be reused
  here: it refuses a table that is already merged.
- **The table holds totals only**, not counts per episode. Replacing previews
  means recounting the podcast from the previews and the PDFs together.
- **Junk words.** Every podcast word is currently in the dashboard list,
  because there are fewer than 5,000. With more text the top-5,000 limit
  starts to apply, but consider a minimum count as well.
- **The Anki deck is separate.** Its `FreqIpm` and `FreqRank` fields don't
  follow this table. Updating them reorders the deck, so ask first.

## Open questions

- Does the site offer one download for everything, or one PDF per episode?
- Should the YouTube transcripts count as part of the same source?
- Are there other podcasts with full transcripts and suitable terms? Another
  speaker would help more than more text from the same one.
