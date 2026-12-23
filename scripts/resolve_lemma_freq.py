"""Resolve a word to its lemma's frequency, and fix the deck's values.

THE RULE

A deck word may be an inflected or short form ("готов", "деньги",
"часы"). The corpus counts for that word live on its LEMMA ("готовый",
"деньга", "час") -- the lemmatiser folded the occurrences there. So the
frequency a deck row should carry is the lemma's.

The subtlety, and the cause of the bug this fixes: the table ALSO keeps a
row for the surface form itself. For most words that row is healthy.
For some it is a RESIDUE -- the lemmatiser folded nearly all of the
occurrences elsewhere, leaving a row that accounts for almost nothing,
with a tiny ipm and a terrible contextual-diversity score. Looking the
surface form up exactly therefore finds a row that is technically right
and practically wrong.

A residue is detectable: the table's `amount` for the row (its total
occurrences) is far smaller than the number of times the token actually
appears in the corpus.

So the resolution order is:

  1. the exact surface form, if its row is NOT a residue
  2. a lemmatised candidate whose part of speech matches the deck's own
     Type field
  3. any lemmatised candidate with a non-residue row

Step 2 needs the POS because the highest-frequency candidate is often a
different WORD: "суть" parses to "быть" (ipm 11548) and "суть" (ipm
21.9), and this deck's "суть" means the noun, not the verb.

Usage:
    resolve_lemma_freq.py --deck <apkg> [--fix]
"""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import subprocess
import sys
import zipfile

import polars as pl

TABLE = "/home/alex/Documents/RusFreqDict/assets/data.parquet"
RAW = "/home/alex/Documents/RusFreqDict/data/raw"

# pymorphy's tags -> the deck's Type spelling
TAG_TO_TYPE = {
    "NOUN": "noun",
    "ADJF": "adjective",
    "ADJS": "adjective",
    "PRF": "adjective",
    "PRTF": "adjective",
    "CMP": "adjective",
    "SUP": "adjective",
    "VERB": "verb",
    "INFN": "verb",
    "ADV": "adverb",
    "ADVB": "adverb",
    "GRND": "adverb",
    "PRON": "pronoun",
    "PREP": "preposition",
    "CONJ": "conjunction",
    "PART": "particle",
    "INTJ": "interjection",
    "NUMR": "num",
    "PRED": "other",
}

# a word with a Type of "other" gives no disambiguation
UNINFORMATIVE = {"other", ""}


def raw_counts(words):
    """The subtitle corpus's count for each of the given surface forms."""
    wanted = set(words)
    counts = collections.Counter()
    with open(f"{RAW}/opensub.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").rsplit(" ", 1)
            if len(parts) == 2 and parts[0] in wanted:
                counts[parts[0]] += int(parts[1])
    return counts


def read_deck(path):
    """The deck's notes: id, word, type, and the frequency fields."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        raw = z.read("collection.anki21b") if "collection.anki21b" in names \
            else z.read("collection.anki21")
        if "collection.anki21b" in names:
            raw = subprocess.run(["zstd", "-d", "-c"], input=raw,
                                 capture_output=True, check=True).stdout
    with open("/tmp/_rlf.anki21", "wb") as f:
        f.write(raw)
    c = sqlite3.connect("file:/tmp/_rlf.anki21?mode=ro", uri=True)
    ntid = [r[0] for r in c.execute("select id,name from notetypes")
            if r[1] == "UltimateV2"][0]
    fields = [r[1] for r in c.execute(
        "select ord,name from fields where ntid=? order by ord", (ntid,))]
    ix = {n: i for i, n in enumerate(fields)}
    out = []
    for nid, flds in c.execute("select id, flds from notes"):
        f = flds.split("\x1f")
        out.append({
            "id": nid,
            "word": f[ix["Word"]].strip(),
            "type": f[ix["Type"]].strip().lower(),
            "rank": f[ix["FreqRank"]].strip(),
            "ipm": f[ix["FreqIpm"]].strip(),
        })
    c.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck",
                    default="/home/alex/Documents/AnkiDecks/"
                            "Lang__Russian__UltimateV2_2212_freq.apkg")
    ap.add_argument("--out", default="/tmp/deck_freq_values.json")
    ap.add_argument("--word", help="resolve a single word instead of the deck")
    ap.add_argument("--type", default="", help="the word's part of speech")
    args = ap.parse_args()

    from pymorphy3 import MorphAnalyzer

    morph = MorphAnalyzer()
    df = pl.read_parquet(TABLE)
    ipm_of = {l_: float(v) for l_, v in df.select("lemma", "ipm").rows()
              if v is not None}
    rank_of = {l_: int(v) for l_, v in df.select("lemma", "rank").rows()
               if v is not None}
    amount_of = {l_: int(v) for l_, v in df.select("lemma", "amount").rows()
                 if v is not None}

    if args.word:
        words = [args.word]
        deck_type = args.type.lower()
        notes = [{"id": 0, "word": args.word, "type": deck_type,
                  "rank": "", "ipm": ""}]
    else:
        deck_type = ""
        notes = read_deck(args.deck)
        words = [n["word"] for n in notes]

    # the candidate lemmas, so we can count those too
    candidates = set()
    for w in words:
        candidates.add(w)
        try:
            for p in morph.parse(w)[:4]:
                candidates.add(p.normal_form)
        except Exception:
            pass
    counts = raw_counts(candidates)
    print(f"counted the corpus for {len(candidates)} forms", file=sys.stderr)

    RESIDUE_MIN_RAW = 50
    RESIDUE_RATIO = 0.5

    def is_residue(lemma, token):
        """True when the table's row for `lemma` accounts for far fewer
        occurrences than the corpus actually has for `token`."""
        if lemma not in amount_of:
            return True
        raw = counts.get(token, 0)
        if raw < RESIDUE_MIN_RAW:
            return False
        return amount_of[lemma] < raw * RESIDUE_RATIO

    def pos_of(parse):
        return TAG_TO_TYPE.get(str(parse.tag).split(",")[0], "other")

    def resolve(word, deck_type):
        """Return (lemma, ipm, rank, how)."""
        # 1. the exact form, if its row is healthy
        if word in ipm_of and not is_residue(word, word):
            return word, ipm_of[word], rank_of.get(word), "exact"

        want = deck_type.lower()
        informative = want not in UNINFORMATIVE

        # 2. a POS-matching candidate
        best = None
        for p in morph.parse(word)[:4]:
            lem = p.normal_form
            if lem not in ipm_of or is_residue(lem, word):
                continue
            if informative and pos_of(p) != want:
                continue
            if best is None or ipm_of[lem] > ipm_of[best]:
                best = lem
        if best:
            return best, ipm_of[best], rank_of.get(best), "lemma+pos"

        # 3. any candidate with a healthy row
        best = None
        for p in morph.parse(word)[:4]:
            lem = p.normal_form
            if lem not in ipm_of or is_residue(lem, word):
                continue
            if best is None or ipm_of[lem] > ipm_of[best]:
                best = lem
        if best:
            return best, ipm_of[best], rank_of.get(best), "lemma"

        # 4. nothing healthy; keep the exact row
        if word in ipm_of:
            return word, ipm_of[word], rank_of.get(word), "exact(residue)"
        return None, None, None, "unresolved"

    if args.word:
        lem, ipm, rank, how = resolve(args.word, deck_type)
        print(f"{args.word!r} -> lemma {lem!r} ipm={ipm} rank={rank} ({how})")
        return 0

    # --- the whole deck ----------------------------------------------------
    values = {}
    changes = []
    unresolved = []
    for n in notes:
        w, t = n["word"], n["type"]
        if not w:
            continue
        lem, ipm, rank, how = resolve(w, t)
        if lem is None:
            unresolved.append(n)
            continue
        values[str(n["id"])] = {
            "word": w, "lemma": lem, "ipm": ipm, "rank": rank, "how": how,
        }
        try:
            old_ipm = float(n["ipm"]) if n["ipm"] else None
        except ValueError:
            old_ipm = None
        try:
            old_rank = int(n["rank"]) if n["rank"] else None
        except ValueError:
            old_rank = None
        if old_ipm is None or abs(ipm - old_ipm) > 0.05 or old_rank != rank:
            changes.append((w, t, old_ipm, old_rank, lem, ipm, rank, how))

    print(f"resolved {len(values)} of {len(notes)} notes")
    print(f"changed: {len(changes)}   unresolved: {len(unresolved)}")
    for n in unresolved:
        print(f"   UNRESOLVED {n['word']!r}")
    print()

    def gain(c):
        return c[5] - (c[2] or 0)

    print(f"{'word':<18} {'type':<11} {'old ipm':<9} {'old rank':<10} "
          f"{'-> lemma':<16} {'new ipm':<9} {'new rank':<9} how")
    for w, t, oi, orank, lem, ipm, rank, how in sorted(changes, key=gain,
                                                       reverse=True):
        print(f"{w:<18} {t:<11} {str(oi):<9} {str(orank):<10} {lem:<16} "
              f"{ipm:<9.1f} {rank:<9} {how}")

    with open(args.out, "w") as f:
        json.dump(values, f, ensure_ascii=False, indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
