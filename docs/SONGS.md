# Plan: LyricsLangLearn

Learn vocabulary from songs. Status: **agreed, not built yet** (2026-12-26).
This plan moves to the new project once that exists.

## Decisions so far

- Song words are a **separate list** and never change the frequency ranking.
- Each song word still shows how common it is elsewhere, above all in the
  **spoken sources** (subtitles and podcast).
- A **separate project** called **LyricsLangLearn**.
- **Paste `Artist - Title` and the rest is automatic:** lyrics, language, base
  forms, meanings, frequencies and translation. The user is asked only when
  something is missing or unsure.
- Translations come from **DeepL**, with an **"Ask AI"** button for more.
- No second language is planned yet.

## Goal

1. **Song vocabulary.** Import a playlist, get the lyrics, and see which words
   the songs use, which are already known or in Anki, and which are worth
   learning.
2. **Study song** (later). Read a song in Russian, translate single words or
   whole lines, and get context and insights about its vocabulary.

## What happens after pasting a song

1. **Find the lyrics** on LRCLIB, a free community lyrics database. A clear match
   on artist and title is used straight away. Otherwise the user picks from a
   short list, or pastes the lyrics.
2. **Detect the language** from the lyrics.
3. **Analyse the words:** base form, meaning, spoken and written frequency,
   In Anki / Known.
4. **Translate the lines** with DeepL and store the result, so each song is
   translated only once.
5. **Show the song**, ready to study.

Steps 1, 2 and 4 are not tied to Russian. A song in a language without frequency
data still gets its lyrics and translation, and the page says that word details
are missing.

## Why a separate project

- Songs, lyrics and translations are not specific to Russian. Only finding the
  base form, the meanings and the frequencies are.
- It can have its own web page instead of Streamlit, which has no built-in way
  to click words in running text. In a normal page that is easy.
- It can have its own login, so lyrics stay private and the frequency dashboard
  can stay as it is.

Keep the Russian parts (base forms, grammar, meanings, frequencies) together in
one module, so another language could be added next to it later. Don't build
anything more general until there is a second language.

### Frequencies come from RusFreqDict

The new site asks RusFreqDict over its API and keeps no copy of the table. The
new `POST /api/lookup` takes many words at once and returns for each one:

- the base form, meaning, overall rank and part of speech
- **spoken:** uses per million in subtitles, number of films, podcast uses
- **written:** uses per million on Wikipedia and in children's literature
- In Anki and Known, from the live lists (the API's Anki flag is a stored copy
  that goes out of date)

The word card then shows spoken and written use side by side, which answers "do
people really say this, or is it just poetic?". Podcast numbers come from only
55,000 words, so show them as a count, not as a rate.

## Two things to settle first

### 1. Spotify can't be linked directly

Its API can read playlists, but the
[Developer Policy](https://developer.spotify.com/personal/documentation/policy)
(version effective 7 January 2027) rules this feature out:

- Section III.5 bans products "integrated with streams or any other content
  from another service, including but not limited to song lyrics".
- III.13 bans analysing Spotify content, and III.14 bans scraping it or feeding
  it to an AI model. The Developer Terms also ban keeping a database of it.

This applies to the user's own public playlist and own API key too, because the
key comes with these terms.

So: no Spotify API, no Spotify login and no scraping of playlist pages.

**Instead, the user supplies the song list**, one `Artist - Title` per line,
pasted into the site. The importer could also read the playlist file from
Spotify's account data download (Account > Privacy), if a sample confirms the
format. New songs are added by pasting again; duplicates are skipped.

### 2. The dashboard is public

`rus.alexrod.dev` opens without a login. Lyrics are copyrighted, so they must
not be shown on an open site. A paid translation service could also be used up by
strangers, and anyone can already change the "known" words.

**The new site needs a login from its first day.** The simplest option is a
password in the Traefik settings in Dokploy. The dashboard doesn't need one for
this, but anyone can still change its "known" words until it gets one.

## Where the data comes from

| Need | Source | Notes |
|---|---|---|
| Song list | Pasted by the user | See above |
| Lyrics | [LRCLIB](https://lrclib.net/docs) | Free, no key. Often has line timings |
| Missing lyrics | Pasted by the user | Same screen, per song |
| Base forms and frequencies | RusFreqDict API | New endpoint, see above |
| Word meanings | `gloss_en` in our table | Covers 95% of the top 5,000 and 85% of the top 20,000 |
| Line translations | DeepL free API | 500,000 characters a month |
| Explanations | An AI model, on request | Provider to be chosen |

LRCLIB had lyrics for all 8 well-known Russian songs tried (Кино, Земфира,
Сплин, Монеточка and others). Less famous songs will do worse. The check only
counted results, so **matching the right version is still untested**: a search
can return live versions, covers and wrong titles.

LRCLIB's rules: name the app in the `User-Agent` (the user approved the link
`https://github.com/Alex23rodriguez/LyricsLangLearn`, not an email), send one request at a time
with a 200-500 ms pause, and wait when it answers 429.

## Storage

- `data/songs.db` (SQLite) in the new project, on persistent storage.
- Add it to `.gitignore` first. **Lyrics and translations are never committed**,
  and tests use made-up text.
- Tables: `songs` (language, artist, title, status, LRCLIB id), `lines` (song, position,
  text, time, translation) and `words` (line, position, form, base form).

## Phase 1: song vocabulary

Pages of the new site:

1. **Import:** paste one song or a whole list, and see each one as ready, unsure
   or missing. Unsure matches are never accepted silently.
2. **Songs:** each with its number of different words and the share already
   known or in Anki, so the easiest songs stand out.
3. **Vocabulary:** base form, meaning, number of songs, spoken and written
   frequency, and In Anki / Known. Sortable by spoken frequency. The number of songs matters more than total uses, because
   one chorus can repeat a word 20 times.

**Why songs stay out of the ranking:** a playlist is a tiny, repetitive, personal
sample, and the podcast showed how a small source makes ranks jump.

**Adding to Anki:** the site only suggests words. Cards still go through the
AnkiServer process: full card proposed, user approves, then sync.

## Phase 2: study song

- **Lyrics view:** Russian lines, with words coloured as known, in Anki or new.
- **Click a word:** base form, meaning, grammar of the form used (such as
  "genitive plural"), rank, and a button to mark it known.
- **Click a line:** show its DeepL translation. Hidden by default, so the user
  can try first.
- **Ask AI:** a button on a word or line that explains the idiom, slang, grammar
  or context. It runs only when clicked, shows that the answer is from AI, and
  stores it so asking again is free.
- **Insights:** new words worth learning first, words shared with other songs,
  and word families.

Limits to expect:
- The base form is a guess without context. `стали` can be "became" or "steel".
  Let the user correct a word, and remember the correction.
- Dictionary meanings miss slang and wordplay. That is what the line
  translation and Ask AI are for.

## Order of work

1. Lookup endpoint in RusFreqDict (`POST /api/lookup`, built).
2. New project with login, importer and lyrics matching, tried on 10-20 of the
   user's songs. Report how many were found and matched correctly.
3. Song list and vocabulary pages.
4. Study view with clickable words and DeepL lines, then Ask AI, then insights.

Review with the user after steps 2 and 3.

## Open questions

1. **DeepL key:** the user creates a free API account. The key goes in the
   deployment settings, never in git or a chat.
2. **Ask AI:** which provider and spending limit? Check current prices and data
   terms first.
3. **Songs:** roughly how many, and are they all in Russian?

DeepL and the AI provider both receive the lyrics they are asked about.
