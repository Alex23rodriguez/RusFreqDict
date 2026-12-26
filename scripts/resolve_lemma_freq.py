"""The final frequency resolver for a deck PACKAGE.

USE resolve_server_freq.py INSTEAD FOR A LIVE COLLECTION.

This script resolves against a deck package. That is the right tool for
a package you are preparing, but it is the wrong tool for a collection
that is already live: the user may have deleted notes on their phone
since the package was exported, and resolving against the package would
produce values for notes that no longer exist -- and applying them
would resurrect them.

For a live collection, pull the server's copy (scripts/pull_server_state.py
in the anki-self-hosted-server skill) and resolve against that word list.

THE RULES

A. SINGLE WORD -- the lemma's frequency.

   A deck word may be an inflected or derived form ('готов', 'принятый',
   'разочарованный'). The corpus counts for it live on its LEMMA: the
   lemmatiser folded the occurrences there. So the word's frequency is
   its lemma's frequency.

   pymorphy gives the lemma as the normal_form of the best parse. When
   that differs from the word, the word IS an inflected form, and the
   lemma's row is the one that holds the counts.

   The part of speech matters when pymorphy offers several parses:
   'суть' parses to 'быть' (ipm 11,548) and to 'суть' (ipm 21.9), and
   this deck means the noun. The deck's own `Type` field decides.

B. SINGLE WORD -- the row is a residue.

   A row is a residue when it accounts for almost none of the corpus's
   occurrences of that word's family: the lemmatiser folded them all
   elsewhere, leaving a row with a small positive ipm and a rank. An
   exact lookup finds it and reports a confidently wrong frequency
   ('готов': 38,243 raw occurrences, a row accounting for 91).

C. COMPOUND -- the real bigram.

   'ванная комната' has a table row -- the hyphenated form
   'ванная-комната' -- but it is an EMPTY SHELL: the corpus never
   contains that token, so the lemmatiser created a placeholder row
   with a count of 1. (A genuinely hyphenated word like 'что-то' really
   does occur, tens of thousands of times; the placeholder is the tell.)

   A compound is one lexical item, so its frequency is not the mean of
   its parts; it is how often the compound actually occurs. We count
   the real bigram in the OPUS subtitle corpus, with inflections
   ('ванной комнате' counts for 'ванная комната'), and scale it onto
   the table's blended scale:

       scale = sum(parts' blended ipm) / sum(parts' ipm_opensub)

   The subtitle corpus's per-million rates and opensub.txt's are
   directly comparable (verified: the ratio is ~1.0 for surface forms),
   so the count is on the same scale as the table's.

D. PHRASE -- the mean of its parts.

   The user asked for this explicitly, so that the phrases do not sit
   at the end of the deck: 'i do not want to wait till the end to learn
   these phrases'. An n-gram count would be the honest number, but it
   would push 'и так далее' (958 occurrences in 100M tokens) to the
   bottom -- exactly what the user does not want.

   Each part is measured by its OWN surface form, not by its lemma: the
   lemma of 'мне' is 'я' (ipm 28,554) and the lemma of 'будь' is
   'быть' (ipm 11,548), which would give 'мне придётся' a frequency of
   14,404 and 'будь здоров' one of 5,802. Both are absurd for phrases
   that occur about 1,500 and 258 times respectively.

   So a part's frequency is its surface form's own share of its lemma's
   occurrences:

       part_ipm = blended(lemma) * count(surface) / family_count(lemma)

   which is exact for the subtitle corpus and proportional for the
   others.

THE RANK

A word that maps to an existing table lemma takes that lemma's stored
rank -- exact, no estimation. Only compounds and phrases need an
estimated rank, and they get the FREQUENCY-ONLY rank, which is the
method the deck's existing phrase ranks were built with:

    rank = len(lemmas) - bisect.bisect_right(sorted_ipms, ipm)

This reproduces the deck's current phrase ranks (15 of 16 exactly),
which is what keeps the deck self-consistent. The table's own `rank`
column is a BLEND of frequency and contextual diversity, and it is not
reproducible for a word that is not in the table -- the blend's
tie-breaking depends on a frame order the parquet does not carry.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
import re
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import polars as pl
from pymorphy3 import MorphAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spelling import everyday  # noqa: E402

TABLE = "/home/alex/Documents/RusFreqDict/assets/data.parquet"
RAW = "/home/alex/Documents/RusFreqDict/data/raw"
OPUS = f"{RAW}/opus/OpenSubtitles.ru-tr.ru"
DECK = "/home/alex/Documents/AnkiDecks/Lang__Russian__UltimateV2_2212_freq.apkg"

# pymorphy tag -> the deck's Type spelling
TAG_TO_TYPE = {
    "NOUN": "noun", "ADJF": "adjective", "ADJS": "adjective",
    "PRF": "adjective", "CMP": "adjective", "SUP": "adjective",
    "VERB": "verb", "INFN": "verb",
    "ADV": "adverb", "ADVB": "adverb", "GRND": "adverb",
    "PRON": "pronoun", "PREP": "preposition", "CONJ": "conjunction",
    "PART": "particle", "INTJ": "interjection", "NUMR": "num",
    "PRED": "other", "PRCL": "other", "PRPS": "other",
}
# a past participle is an adjective in this deck's convention
PARTICIPLE_AS_ADJECTIVE = {"PRTF"}
UNINFORMATIVE = {"other", ""}
RESIDUE_RATIO = 0.5
MIN_RAW_FOR_RESIDUE_TEST = 50
# a hyphenated row whose corpus count is below this is a placeholder
# the lemmatiser created, not a token the corpus contains
PLACEHOLDER_MAX = 50


def read_deck(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        raw = z.read("collection.anki21b") if "collection.anki21b" in names \
            else z.read("collection.anki21")
        if "collection.anki21b" in names:
            raw = subprocess.run(["zstd", "-d", "-c"], input=raw,
                                 capture_output=True, check=True).stdout
    with open("/tmp/_rlf5.anki21", "wb") as f:
        f.write(raw)
    c = sqlite3.connect("file:/tmp/_rlf5.anki21?mode=ro", uri=True)
    ntid = [r[0] for r in c.execute("select id,name from notetypes")
            if r[1] == "UltimateV2"][0]
    fields = [r[1] for r in c.execute(
        "select ord,name from fields where ntid=? order by ord", (ntid,))]
    ix = {n: i for i, n in enumerate(fields)}
    out = []
    for nid, flds in c.execute("select id, flds from notes"):
        f = flds.split("\x1f")
        out.append({"id": nid, "word": f[ix["Word"]].strip(),
                    "type": f[ix["Type"]].strip().lower(),
                    "rank": f[ix["FreqRank"]].strip(),
                    "ipm": f[ix["FreqIpm"]].strip()})
    c.close()
    return out


def family(morph, word):
    """The word's own surface forms.

    pymorphy3's `Parse.lexeme` is a LIST of Parses -- one per inflection
    of the word -- so the inflections are `{p.word for p in
    parse.lexeme}`. (`Parse` has no `.lemma` and no `.forms`; the
    analyzer's `get_lexeme()` wants a parsed form, not a string.)
    """
    out = {word}
    try:
        parses = morph.parse(word)
        if parses:
            out |= {p.word.lower() for p in parses[0].lexeme if p.word}
    except Exception:  # noqa: BLE001
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", default=DECK)
    ap.add_argument("--out", default="/tmp/deck_freq_values5.json")
    ap.add_argument("--report", default="/tmp/deck_freq_report5.txt")
    ap.add_argument("--word")
    ap.add_argument("--type", default="")
    args = ap.parse_args()

    morph = MorphAnalyzer()
    df = pl.read_parquet(TABLE)
    ipm_of = {l_: float(v) for l_, v in df.select("lemma", "ipm").rows() if v is not None}
    rank_of = {l_: int(v) for l_, v in df.select("lemma", "rank").rows() if v is not None}
    amount_of = {l_: int(v) for l_, v in df.select("lemma", "amount").rows() if v is not None}
    sub_ipm_of = {l_: float(v) for l_, v in df.select("lemma", "ipm_opensub").rows()
                  if v is not None}
    # the corpus count of each lemma's whole inflected family, in the
    # subtitle corpus -- this is the count the lemmatiser produced
    sub_freq = {l_: int(v) for l_, v in df.select("lemma", "freq_opensub").rows()
                if v is not None}
    ascending = sorted(ipm_of.values())

    def rank_for_ipm(v):
        """The frequency-only rank -- the deck's existing phrase method."""
        return len(ipm_of) - bisect.bisect_right(ascending, v)

    notes = read_deck(args.deck)
    if args.word:
        notes = [{"id": 0, "word": args.word, "type": args.type.lower(),
                  "rank": "", "ipm": ""}]

    # --- the corpus counts --------------------------------------------------
    # every form we might need: the deck words, their lemmas, their parts,
    # and the inflections of those parts
    forms = set()
    for n in notes:
        w = n["word"]
        forms.add(w)
        for p in morph.parse(w)[:6]:
            forms.add(everyday(p.normal_form))
        for part in w.split():
            forms.add(part)
            forms |= family(morph, part)
            for p in morph.parse(part)[:6]:
                forms.add(everyday(p.normal_form))
    counts = collections.Counter()
    total_raw = 0
    with open(f"{RAW}/opensub.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").rsplit(" ", 1)
            if len(parts) == 2:
                n = int(parts[1])
                total_raw += n
                if parts[0] in forms:
                    counts[parts[0]] += n

    # the lemmatised family count of each lemma, from the table
    def family_count(lemma):
        """The corpus count of the lemma's whole inflected family."""
        s = sub_ipm_of.get(lemma)
        if not s:
            return None
        return s * total_raw / 1e6

    # the forms that map to each lemma, so the residue test can sum them
    forms_by_lemma = collections.defaultdict(set)
    for n in notes:
        w = n["word"]
        for p in morph.parse(w)[:6]:
            forms_by_lemma[everyday(p.normal_form)].add(w)

    def form_total(lemma):
        return sum(counts.get(f, 0) for f in forms_by_lemma.get(lemma, {lemma}))

    def is_residue(lemma, token):
        """Is this row a residue -- a row holding almost none of the
        corpus's occurrences of the word?

        The test compares the row's `freq_opensub` (the corpus count of
        that lemma's whole inflected family) against the raw count of
        the token itself. When the lemmatiser folded the token's
        occurrences onto a different lemma, the row keeps only the
        handful that could not be mapped.

        `freq_opensub` is the right column, not `amount`: `amount`
        sums all four corpora, so a word that is rare in the subtitles
        but common elsewhere looks healthy. The subtitle count is the
        one the lemmatiser saw. (Measured: this test flags 30 of the
        deck's words, `amount` flags 28 -- the two it misses are
        'распространённый' and 'запрещённый', the participles.)
        """
        row = sub_freq.get(lemma)
        if row is None:
            return True
        raw = counts.get(token, 0)
        if raw < MIN_RAW_FOR_RESIDUE_TEST:
            return False
        return row < raw * RESIDUE_RATIO

    def resolve_single(word, want):
        """(lemma, ipm, rank, how) for a single word."""
        informative = want not in UNINFORMATIVE

        def healthy(lem):
            return lem in ipm_of and not is_residue(lem, word)

        # the candidate lemmas, POS-preferred
        pos_ok, rest = [], []
        for p in morph.parse(word)[:6]:
            lem = everyday(p.normal_form)
            if lem not in ipm_of:
                continue
            tag = str(p.tag).split(",")[0]
            pt = TAG_TO_TYPE.get(tag, "other")
            if tag in PARTICIPLE_AS_ADJECTIVE and want == "adjective":
                pt = "adjective"
            entry = (p, lem, pt)
            (pos_ok if (not informative or pt == want) else rest).append(entry)
        pool = pos_ok + rest

        # 1. the word's own row, if it is healthy. The deck's exact
        #    spelling is what the card says, so it keeps its own
        #    frequency when that row is sound.
        if word in ipm_of and not is_residue(word, word):
            return word, ipm_of[word], rank_of.get(word), "exact"

        # 2. THE LEMMA. When the word is an inflected or derived form,
        #    the corpus counts live on its lemma -- the lemmatiser
        #    folded them there. This is the user's rule: "the freq
        #    should be on the lemma so its consistent with the ranking".
        #    'распространённый' is a participle of 'распространить',
        #    and 4,700 of the corpus's occurrences of its family went to
        #    the infinitive.
        for p, lem, pt in pool:
            if lem != word and healthy(lem):
                how = "lemma+pos" if (informative and pt == want) else "lemma"
                return lem, ipm_of[lem], rank_of.get(lem), how

        # 3. any candidate with a healthy row
        for p, lem, pt in pool:
            if healthy(lem):
                return lem, ipm_of[lem], rank_of.get(lem), "lemma"

        # 4. nothing healthy; keep the exact row
        if word in ipm_of:
            return word, ipm_of[word], rank_of.get(word), "exact(residue)"
        return None, None, None, "unresolved"

    # --- the compounds: the real bigram counts -----------------------------
    compounds = []
    for n in notes:
        w = n["word"]
        if " " not in w:
            continue
        hy = w.replace(" ", "-")
        if hy in ipm_of and counts.get(hy, 0) < PLACEHOLDER_MAX:
            compounds.append(n)
    bigrams = {}
    if compounds:
        print(f"counting {len(compounds)} compound bigrams in the OPUS corpus",
              file=sys.stderr)
        targets = {}
        for n in compounds:
            p1, p2 = n["word"].split()[:2]
            targets[n["word"]] = (family(morph, p1), family(morph, p2))
        token_re = re.compile(r"[а-яё]+", re.IGNORECASE)
        big = collections.Counter()
        total_words = 0
        with open(OPUS, encoding="utf-8", errors="replace") as f:
            for line in f:
                words = token_re.findall(line.lower())
                total_words += len(words)
                for i in range(len(words) - 1):
                    bg = (words[i], words[i + 1])
                    for phrase, (v1, v2) in targets.items():
                        if bg[0] in v1 and bg[1] in v2:
                            big[phrase] += 1
        for phrase, cnt in big.items():
            bigrams[phrase] = (cnt, cnt / total_words * 1e6 if total_words else 0.0)

    # --- resolve ------------------------------------------------------------
    values = {}
    for n in notes:
        w, t = n["word"], n["type"]
        if not w:
            continue
        want = t.lower()

        # a compound: the real bigram, scaled onto the blended scale
        if w in bigrams:
            parts = w.split()
            blended_parts = sum(ipm_of.get(p, 0.0) for p in parts)
            opensub_parts = sum(sub_ipm_of.get(p, 0.0) for p in parts)
            scale = (blended_parts / opensub_parts) if opensub_parts else 1.0
            ipm = bigrams[w][1] * scale
            values[str(n["id"])] = {"word": w, "lemma": w, "ipm": ipm,
                                    "rank": rank_for_ipm(ipm),
                                    "how": "compound-bigram"}
            continue

        # a phrase: the mean of its parts, each part by its OWN surface form
        if " " in w:
            parts = [p for p in w.split() if p]
            vals = []
            for p in parts:
                ipm_p = None
                parses = morph.parse(p)
                if parses:
                    lem = everyday(parses[0].normal_form)
                    fc = family_count(lem)
                    c = counts.get(p, 0)
                    if fc and c:
                        ipm_p = ipm_of.get(lem, 0.0) * c / fc
                if ipm_p is None:
                    ipm_p = ipm_of.get(p, 0.0)
                vals.append(ipm_p)
            if any(vals):
                ipm = sum(vals) / len(vals)
                values[str(n["id"])] = {"word": w, "lemma": w, "ipm": ipm,
                                        "rank": rank_for_ipm(ipm),
                                        "how": "phrase-mean"}
                continue

        # a single word
        lem, ipm, rank, how = resolve_single(w, want)
        if ipm is None:
            continue
        values[str(n["id"])] = {"word": w, "lemma": lem, "ipm": ipm,
                                "rank": rank, "how": how}

    # --- the report ---------------------------------------------------------
    out = []
    changes = []
    for n in notes:
        v = values.get(str(n["id"]))
        if not v:
            continue
        try:
            oi = float(n["ipm"]) if n["ipm"] else None
        except ValueError:
            oi = None
        try:
            orank = int(n["rank"]) if n["rank"] else None
        except ValueError:
            orank = None
        if oi is None or abs(v["ipm"] - oi) > 0.05 or orank != v["rank"]:
            changes.append((n["word"], n["type"], oi, orank, v))

    out.append(f"resolved {len(values)} of {len(notes)} notes")
    out.append(f"changed: {len(changes)}")
    out.append("")
    out.append(f"{'word':<20} {'type':<11} {'old ipm':<9} {'old rank':<10} "
               f"{'new ipm':<9} {'new rank':<10} how")
    for w, t, oi, orank, v in sorted(changes, key=lambda c: -(c[4]["ipm"] - (c[2] or 0))):
        out.append(f"{w:<20} {t:<11} {str(oi):<9} {str(orank):<10} "
                   f"{v['ipm']:<9.1f} {v['rank']:<10} {v['how']}")

    if compounds:
        out.append("")
        out.append("=" * 78)
        out.append("the compounds: the real bigram, with inflections")
        out.append("=" * 78)
        for n in compounds:
            w = n["word"]
            parts = w.split()
            blended_parts = sum(ipm_of.get(p, 0.0) for p in parts)
            opensub_parts = sum(sub_ipm_of.get(p, 0.0) for p in parts)
            scale = (blended_parts / opensub_parts) if opensub_parts else 1.0
            cnt, rate = bigrams.get(w, (0, 0.0))
            v = values[str(n["id"])]
            hy = w.replace(" ", "-")
            out.append(f"  {w}")
            out.append(f"     the corpus's count of the hyphenated form "
                       f"'{hy}': {counts.get(hy, 0):,} (a placeholder, so the "
                       f"table's row is an empty shell)")
            out.append(f"     {cnt:,} real occurrences in the subtitle corpus "
                       f"(ipm {rate:.2f})")
            out.append(f"     the scale factor: {scale:.3f}")
            out.append(f"     -> ipm {v['ipm']:.1f}, rank {v['rank']}   "
                       f"(the table's row says ipm {ipm_of.get(hy, 0):.2f}, "
                       f"rank {rank_of.get(hy)})")

    unresolved = [n for n in notes if str(n["id"]) not in values]
    out.append("")
    out.append(f"unresolved: {len(unresolved)}")
    for n in unresolved:
        out.append(f"   {n['word']!r} (type={n['type']})")

    text = "\n".join(out)
    with open(args.report, "w") as f:
        f.write(text + "\n")
    print(text)
    with open(args.out, "w") as f:
        json.dump(values, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
