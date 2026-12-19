"""Etymological enrichment for the Russian frequency table.

One pass over the Kaikki Wiktionary extract, pulling out the linguistic
relationships that a frequency table alone cannot show:

* **cognates** -- the ``cog`` etymology template names words in other
  languages that share a root. Filtered to English, Spanish, French, German
  and Italian, since those are the languages a learner here is likely to
  recognise.
* **roots** -- the ``root`` template gives the reconstructed Proto-Indo-
  European or Proto-Slavic root.
* **derivations** -- the ``af`` template gives the base word and the
  affix: ``водка`` = ``вода́`` + ``-ка``. Reversed, this groups words into
  suffix and prefix families.
* **related words** -- the ``related`` field lists derivational relatives.
* **example sentences** -- bilingual examples from Wiktionary.

The result is cached to parquet, keyed by lemma, so a rebuild does not repeat
the pass.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

# Cognate languages worth surfacing. Ukrainian, Polish and Czech are more
# frequent in the source data, but they are less useful to flag for a
# Spanish-speaking learner.
COGNATE_LANGS = ("en", "es", "fr", "de", "it")

# Templates that express a derivation from a base word, and which slot
# holds the base and which the affix.
AFFIX_TEMPLATES = ("af", "af+")

# Templates that express borrowing from another language.
SOURCE_TEMPLATES = ("der", "der+", "bor", "bor+")

# Template that gives the reconstructed root.
ROOT_TEMPLATES = ("root", "root+")

# Templates that name a cognate.
COGNATE_TEMPLATES = ("cog",)

STRESS_MARK = re.compile(r"́|̀|ͯ")
HTML_TAG = re.compile(r"<[^>]+>")
# Wiktionary template arguments carry annotations: "вода́<t:water>".
TEMPLATE_ARG = re.compile(r"<[^>]*>")


def strip_stress(word: str) -> str:
    """Remove the combining acute/grave accents Russian Wiktionary adds."""
    return STRESS_MARK.sub("", word).strip()


def clean_template_arg(value: str | None) -> str:
    """Strip annotations and stress marks from a template argument.

    ``вода́<t:water>`` becomes ``вода``.
    """
    if not value:
        return ""
    return strip_stress(TEMPLATE_ARG.sub("", value)).strip()


def base_key(word: str) -> str:
    """The lookup key for a base word: lower-cased, no stress, no annotations.

    Lower-casing matters: Wiktionary writes the base of ``вода́`` with a
    stress mark and capitalises some bases, but the frequency table's
    lemmas are lower-case.
    """
    return clean_template_arg(word).lower()


def is_cognate_target(lang: str | None) -> bool:
    """Whether a cognate's language is one we want to flag."""
    return lang in COGNATE_LANGS


def extract_record(record: dict) -> dict:
    """Pull the enrichment fields out of one Kaikki entry."""
    out = {
        "cognate_langs": [],
        "cognates": [],
        "root": "",
        "base_word": "",
        "morpheme": "",
        "morpheme_type": "",
        "related_words": [],
        "morphemes": [],
        "examples": [],
        "etymology_source": "",
        "etymology_text": "",
    }

    # --- cognates, roots, derivations ------------------------------------
    for template in record.get("etymology_templates") or []:
        name = template.get("name")
        args = template.get("args") or {}

        if name in COGNATE_TEMPLATES:
            lang = args.get("1")
            other = clean_template_arg(args.get("2"))
            gloss = args.get("4") or ""
            if other and is_cognate_target(lang):
                out["cognate_langs"].append(lang)
                out["cognates"].append(
                    {"lang": lang, "word": other, "gloss": gloss}
                )

        elif name in ROOT_TEMPLATES:
            if not out["root"]:
                out["root"] = clean_template_arg(args.get("3"))

        elif name in AFFIX_TEMPLATES:
            # args: 1=language, 2=base word, 3=affix
            base = clean_template_arg(args.get("2"))
            affix = clean_template_arg(args.get("3"))
            if base and affix and not out["base_word"]:
                out["base_word"] = base
                out["morpheme"] = affix
                if affix.startswith("-"):
                    out["morpheme_type"] = "suffix"
                elif affix.endswith("-"):
                    out["morpheme_type"] = "prefix"
                else:
                    out["morpheme_type"] = "infix"

        elif name in SOURCE_TEMPLATES and not out["etymology_source"]:
            # args: 1=language of the source, 2=source language, 3=word
            lang = args.get("2")
            word = clean_template_arg(args.get("3"))
            if lang and word:
                out["etymology_source"] = f"{lang}:{word}"

    # --- related words and morphemes -------------------------------------
    for related in record.get("related") or []:
        word = related.get("word")
        if not word:
            continue
        tags = related.get("tags") or []
        # A bare morpheme is listed as a related word with a leading or
        # trailing hyphen: "теле-", "-фо́н".
        if word.startswith("-") or word.endswith("-"):
            out["morphemes"].append(strip_stress(word))
        elif any("deriv" in tag for tag in tags):
            out["related_words"].append(strip_stress(word))
        else:
            out["related_words"].append(strip_stress(word))

    # --- example sentences ------------------------------------------------
    for sense in record.get("senses") or []:
        for example in sense.get("examples") or []:
            text = example.get("text")
            translation = example.get("translation") or example.get("english")
            if not text or not translation:
                continue
            text = HTML_TAG.sub("", text).strip()
            if not text:
                continue
            out["examples"].append(
                {"ru": text, "en": translation.strip()}
            )
        if len(out["examples"]) >= 4:
            break

    # --- etymology prose --------------------------------------------------
    text = (record.get("etymology_text") or "").strip()
    if text:
        out["etymology_text"] = text[:600]

    # Deduplicate while preserving order.
    out["cognate_langs"] = list(dict.fromkeys(out["cognate_langs"]))
    out["related_words"] = list(dict.fromkeys(out["related_words"]))
    out["morphemes"] = list(dict.fromkeys(out["morphemes"]))

    return out


def build_enrichment(
    kaikki_path: Path,
    lemmas: set[str],
    cache_path: Path | None = None,
    max_examples: int = 4,
) -> pl.DataFrame:
    """Build the per-lemma enrichment frame.

    Only the requested ``lemmas`` are extracted; everything else in the
    950 MB extract is skipped, which keeps the pass to a single sweep.
    """
    if cache_path is not None and cache_path.exists():
        cached = pl.read_parquet(cache_path)
        if set(cached["lemma"].to_list()) >= lemmas:
            return cached

    by_lemma: dict[str, dict] = {}
    with kaikki_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("lang_code") != "ru":
                continue
            lemma = record.get("word")
            if not lemma or lemma not in lemmas:
                continue

            data = extract_record(record)
            data["lemma"] = lemma
            data["examples"] = data["examples"][:max_examples]
            data["is_cognate"] = bool(data["cognate_langs"])
            for lang in COGNATE_LANGS:
                data[f"cognate_{lang}"] = lang in data["cognate_langs"]

            # The extract has one entry per part of speech, so a lemma can
            # appear several times. Merge them rather than duplicating rows:
            # keep the first record's fields, but union the lists.
            existing = by_lemma.get(lemma)
            if existing is None:
                by_lemma[lemma] = data
            else:
                for field in ("cognate_langs", "related_words", "morphemes"):
                    existing[field] = list(
                        dict.fromkeys(existing[field] + data[field])
                    )
                existing["cognates"] = existing["cognates"] + [
                    c for c in data["cognates"] if c not in existing["cognates"]
                ]
                existing["examples"] = (existing["examples"] + data["examples"])[
                    :max_examples
                ]
                existing["is_cognate"] = existing["is_cognate"] or data["is_cognate"]
                for lang in COGNATE_LANGS:
                    existing[f"cognate_{lang}"] = (
                        existing[f"cognate_{lang}"] or data[f"cognate_{lang}"]
                    )
                for field in ("root", "base_word", "morpheme", "morpheme_type",
                              "etymology_source", "etymology_text"):
                    if not existing[field] and data[field]:
                        existing[field] = data[field]

    frame = pl.DataFrame(
        list(by_lemma.values()),
        schema={
            "lemma": pl.String,
            "is_cognate": pl.Boolean,
            "cognate_langs": pl.List(pl.String),
            "cognates": pl.List(pl.Struct({"lang": pl.String, "word": pl.String, "gloss": pl.String})),
            "root": pl.String,
            "base_word": pl.String,
            "morpheme": pl.String,
            "morpheme_type": pl.String,
            "related_words": pl.List(pl.String),
            "morphemes": pl.List(pl.String),
            "examples": pl.List(pl.Struct({"ru": pl.String, "en": pl.String})),
            "etymology_source": pl.String,
            "etymology_text": pl.String,
            "cognate_en": pl.Boolean,
            "cognate_es": pl.Boolean,
            "cognate_fr": pl.Boolean,
            "cognate_de": pl.Boolean,
            "cognate_it": pl.Boolean,
        },
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(cache_path)
    return frame


def build_families(enrichment: pl.DataFrame) -> pl.DataFrame:
    """Group words into suffix, prefix and root families.

    Returns a frame with ``family`` (the morpheme or root), ``kind``
    (``suffix`` / ``prefix`` / ``root``) and ``members`` (the lemmas).
    """
    families: dict[tuple[str, str], list[str]] = {}

    for row in enrichment.select(
        "lemma", "morpheme", "morpheme_type", "root"
    ).iter_rows(named=True):
        lemma = row["lemma"]
        if row["morpheme_type"] and row["morpheme"]:
            key = (row["morpheme_type"], row["morpheme"])
            families.setdefault(key, []).append(lemma)
        if row["root"]:
            families.setdefault(("root", row["root"]), []).append(lemma)

    rows = [
        {"kind": kind, "family": family, "members": sorted(set(members))}
        for (kind, family), members in families.items()
    ]
    return pl.DataFrame(
        rows,
        schema={
            "kind": pl.String,
            "family": pl.String,
            "members": pl.List(pl.String),
        },
    ).sort("kind", "family")


def build_base_relations(enrichment: pl.DataFrame) -> pl.DataFrame:
    """Invert the derivation relation: base word -> the words derived from it.

    ``водка`` has base ``вода``; this produces the reverse edge so the
    morphology tab can show every derived form of a base.
    """
    rows = []
    for row in enrichment.select("lemma", "base_word", "morpheme").iter_rows(named=True):
        if not row["base_word"]:
            continue
        rows.append(
            {
                "base_word": row["base_word"],
                "base_key": base_key(row["base_word"]),
                "derived": row["lemma"],
                "morpheme": row["morpheme"],
            }
        )
    if not rows:
        return pl.DataFrame(
            {
                "base_word": [],
                "base_key": [],
                "derived": [],
                "morpheme": [],
            },
            schema={
                "base_word": pl.String,
                "base_key": pl.String,
                "derived": pl.String,
                "morpheme": pl.String,
            },
        )
    return pl.DataFrame(rows).sort("base_key")


if __name__ == "__main__":  # pragma: no cover - manual helper
    import time

    root = Path(__file__).resolve().parent
    started = time.time()
    table = pl.read_parquet(root / "assets" / "data.parquet")
    top = set(table.head(20_000).get_column("lemma").to_list())
    frame = build_enrichment(
        root / "data" / "raw" / "kaikki.jsonl",
        top,
        root / "data" / "cache" / "enrichment.parquet",
    )
    print(f"enriched {frame.height:,} lemmas in {time.time() - started:.0f}s")
    print(
        frame.select(
            pl.col("is_cognate").sum().alias("cognates"),
            pl.col("root").is_not_null().sum().alias("roots"),
            pl.col("base_word").is_not_null().sum().alias("bases"),
        )
    )


def build_side_tables(enrichment: pl.DataFrame, data_dir: Path) -> dict[str, pl.DataFrame]:
    """Build and cache the tables the morphology tab needs.

    Three views of the same derivational structure:

    * ``families`` -- morpheme or root -> the words built on it
    * ``bases`` -- base word -> the words derived from it
    * ``morphemes`` -- every distinct affix with its member count
    """
    families = build_families(enrichment)
    bases = build_base_relations(enrichment)

    data_dir.mkdir(parents=True, exist_ok=True)
    families.write_parquet(data_dir / "families.parquet")
    bases.write_parquet(data_dir / "bases.parquet")

    morphemes = (
        families.filter(pl.col("kind") != "root")
        .with_columns(pl.col("members").list.len().alias("count"))
        .select("kind", "family", "count")
        .sort("count", descending=True)
    )
    morphemes.write_parquet(data_dir / "morphemes.parquet")

    return {
        "families": families,
        "bases": bases,
        "morphemes": morphemes,
    }
