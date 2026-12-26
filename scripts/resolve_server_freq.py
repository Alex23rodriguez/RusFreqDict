"""Resolve the frequencies for the SERVER's word list, not the old .apkg's.

The user synced, and 11 notes are gone from the collection: 'видеть',
'день', 'идти', 'новый', 'ноль', 'первый', 'рука', 'семь', and the
three number phrases 'сто один', 'тридцать один', 'тысяча один'.

Those are the user's decisions (they deleted them, presumably because
they were redundant with their own knowledge). The fix must not
resurrect them, and must not write values for them.

So the resolver takes the WORD LIST from the server's state file rather
than from the .apkg, and resolves each server note by its word.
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

TAG_TO_TYPE = {
    "NOUN": "noun", "ADJF": "adjective", "ADJS": "adjective",
    "PRF": "adjective", "CMP": "adjective", "SUP": "adjective",
    "VERB": "verb", "INFN": "verb",
    "ADV": "adverb", "ADVB": "adverb", "GRND": "adverb",
    "PRON": "pronoun", "PREP": "preposition", "CONJ": "conjunction",
    "PART": "particle", "INTJ": "interjection", "NUMR": "num",
    "PRED": "other", "PRCL": "other", "PRPS": "other",
}
PARTICIPLE_AS_ADJECTIVE = {"PRTF"}
UNINFORMATIVE = {"other", ""}
RESIDUE_RATIO = 0.5
MIN_RAW_FOR_RESIDUE_TEST = 50
# a residue row holds only the handful of occurrences that could not be
# mapped to another lemma, so its corpus count is tiny in absolute terms
RESIDUE_ABSOLUTE_MAX = 100
PLACEHOLDER_MAX = 50


def read_deck(path):
    """The deck's field VALUES, for the words the deck has."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        raw = z.read("collection.anki21b") if "collection.anki21b" in names \
            else z.read("collection.anki21")
        if "collection.anki21b" in names:
            raw = subprocess.run(["zstd", "-d", "-c"], input=raw,
                                 capture_output=True, check=True).stdout
    with open("/tmp/_srv.anki21", "wb") as f:
        f.write(raw)
    c = sqlite3.connect("file:/tmp/_srv.anki21?mode=ro", uri=True)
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
    ap.add_argument("--server-state", default="/tmp/server_state.json")
    ap.add_argument("--deck", default=DECK)
    ap.add_argument("--out", default="/tmp/server_freq_values.json")
    ap.add_argument("--report", default="/tmp/server_freq_report.txt")
    args = ap.parse_args()

    server = json.load(open(args.server_state))
    deck_notes = read_deck(args.deck)
    deck_by_word = {}
    for n in deck_notes:
        deck_by_word.setdefault(n["word"], n)

    # THE SERVER'S notes are the target set
    notes = [{"id": n["id"], "word": n["word"], "type": n["type"],
              "rank": n["rank"], "ipm": n["ipm"]} for n in server["notes"]]
    print(f"the server's notes: {len(notes)}", file=sys.stderr)
    missing = [n["word"] for n in notes if n["word"] not in deck_by_word]
    if missing:
        print(f"WARNING: {len(missing)} server notes are not in the .apkg: "
              f"{missing[:10]}", file=sys.stderr)

    morph = MorphAnalyzer()
    df = pl.read_parquet(TABLE)
    ipm_of = {l_: float(v) for l_, v in df.select("lemma", "ipm").rows() if v is not None}
    rank_of = {l_: int(v) for l_, v in df.select("lemma", "rank").rows() if v is not None}
    amount_of = {l_: int(v) for l_, v in df.select("lemma", "amount").rows() if v is not None}
    sub_ipm_of = {l_: float(v) for l_, v in df.select("lemma", "ipm_opensub").rows()
                  if v is not None}
    sub_freq = {l_: int(v) for l_, v in df.select("lemma", "freq_opensub").rows()
                if v is not None}
    ascending = sorted(ipm_of.values())

    def rank_for_ipm(v):
        return len(ipm_of) - bisect.bisect_right(ascending, v)

    # --- the corpus counts --------------------------------------------------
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

    def family_count(lemma):
        s = sub_ipm_of.get(lemma)
        return s * total_raw / 1e6 if s else None

    def is_residue(lemma, token):
        """Is this row a residue -- a row holding almost none of the
        corpus's occurrences of the word?

        The arithmetic: `freq_opensub` is the corpus count of that
        lemma's whole inflected family, and the token is a member of
        that family, so a healthy row's count is at least the token's
        own count. A row whose count is much smaller had its
        occurrences mapped to a different lemma.

        Two branches, because one threshold cannot serve both:

        * a frequent word (raw >= 50) is a residue when its row holds
          less than HALF the token's own occurrences. 'банка' occurs
          3,435 times and its row holds 605 -- the other 2,830 went to
          'банк', which is the genitive, so the card means the bank.
          'суть' occurs 5,406 times and its row holds 3,283 -- more
          than half, so it is healthy and stays the noun.

        * a rare word (raw < 50) is a residue whenever its row holds
          less than the token's own count. There is not enough signal
          for a ratio, but the direction is still meaningful: the
          participles 'распространённый' (row 0, token 40) and
          'запрещённый' (row 8, token 26) had their occurrences sent
          to the infinitive.

        `freq_opensub` is the right column, not `amount`: `amount`
        sums all four corpora, so a word that is rare in the subtitles
        but common elsewhere looks healthy. The subtitle count is the
        one the lemmatiser saw.
        """
        row = sub_freq.get(lemma)
        if row is None:
            return True
        raw = counts.get(token, 0)
        if raw < 1:
            return False
        if raw >= MIN_RAW_FOR_RESIDUE_TEST:
            return row < raw * RESIDUE_RATIO
        return row < raw

    def resolve_single(word, want):
        informative = want not in UNINFORMATIVE

        def healthy(lem):
            return lem in ipm_of and not is_residue(lem, word)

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

        if word in ipm_of and not is_residue(word, word):
            return word, ipm_of[word], rank_of.get(word), "exact"
        for p, lem, pt in pool:
            if lem != word and healthy(lem):
                how = "lemma+pos" if (informative and pt == want) else "lemma"
                return lem, ipm_of[lem], rank_of.get(lem), how
        for p, lem, pt in pool:
            if healthy(lem):
                return lem, ipm_of[lem], rank_of.get(lem), "lemma"
        if word in ipm_of:
            return word, ipm_of[word], rank_of.get(word), "exact(residue)"
        return None, None, None, "unresolved"

    # --- the compounds -------------------------------------------------------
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
        print(f"counting {len(compounds)} compound bigrams", file=sys.stderr)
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

    # --- resolve -------------------------------------------------------------
    values = {}
    for n in notes:
        w, t = n["word"], n["type"]
        if not w:
            continue
        want = t.lower()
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

    out.append(f"the server's notes: {len(notes)}")
    out.append(f"resolved: {len(values)}")
    out.append(f"changed: {len(changes)}")
    out.append("")
    out.append(f"{'word':<20} {'type':<11} {'old ipm':<9} {'old rank':<10} "
               f"{'new ipm':<9} {'new rank':<10} how")
    for w, t, oi, orank, v in sorted(changes, key=lambda c: -(c[4]["ipm"] - (c[2] or 0))):
        out.append(f"{w:<20} {t:<11} {str(oi):<9} {str(orank):<10} "
                   f"{v['ipm']:<9.1f} {v['rank']:<10} {v['how']}")

    # the notes the user deleted must NOT be in the output
    gone = [n["word"] for n in deck_notes if n["word"] not in
            {x["word"] for x in notes}]
    out.append("")
    out.append(f"the user's deleted notes (must not be resurrected): {len(gone)}")
    for w in gone:
        present = any(v["word"] == w for v in values.values())
        out.append(f"   {w!r}  in the output: {present}")
        if present:
            out.append("   *** ERROR: a deleted note is in the output ***")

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
