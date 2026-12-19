"""Russian frequency dictionary -- interactive dashboard.

Run with:

    uv run streamlit run dashboard/app.py

Four tabs:

* **Explorer** -- browse the top 20,000 words by frequency, filter and sort
* **Word** -- everything known about one word
* **Morphology** -- suffix, prefix and root families
* **Weights** -- try different corpus weightings and see the ranking change
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import data, queries  # noqa: E402

st.set_page_config(
    page_title="Russian Frequency Dictionary",
    page_icon="🇷🇺",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the frequency table...")
def get_table() -> pl.DataFrame:
    """The full table, shared across every rerun."""
    return data.load_table()


@st.cache_resource(show_spinner="Loading the browse slice...")
def get_browse() -> pl.DataFrame:
    """The top 20,000 words."""
    return data.load_browse()


@st.cache_resource(show_spinner="Loading etymologies...")
def get_enrichment() -> pl.DataFrame:
    """Etymological enrichment, keyed by lemma."""
    return data.load_enrichment()


@st.cache_resource(show_spinner="Building families...")
def get_families() -> pl.DataFrame:
    return data.load_families()


@st.cache_resource(show_spinner="Building base relations...")
def get_bases() -> pl.DataFrame:
    return data.load_bases()


@st.cache_resource(show_spinner="Loading morphemes...")
def get_morphemes() -> pl.DataFrame:
    return data.load_morphemes()


@st.cache_data(show_spinner=False)
def get_anki_words() -> frozenset[str]:
    return frozenset(data.load_anki_words())


def apply_anki_flags(frame: pl.DataFrame) -> pl.DataFrame:
    """Mark the words already in the user's Anki collection."""
    marked = get_anki_words()
    if not marked:
        return frame.with_columns(pl.lit(False).alias("in_anki"))
    return frame.with_columns(
        pl.col("lemma").is_in(list(marked)).alias("in_anki")
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar() -> dict:
    """The filter sidebar, shared by the Explorer tab."""
    st.sidebar.header("Filters")

    filters: dict = {}

    filters["search"] = st.sidebar.text_input(
        "Search",
        placeholder="Russian or English substring",
        help="Matches the Russian lemma or the English gloss.",
    )

    all_pos = sorted(get_browse()["pos"].unique().to_list())
    filters["pos"] = st.sidebar.multiselect(
        "Part of speech", all_pos, default=[]
    )

    filters["cognate_langs"] = st.sidebar.multiselect(
        "Cognate with",
        [queries.COGNATE_LANG_NAMES[lang] for lang in queries.COGNATE_LANGS],
        default=[],
        help="Words that share a root with a word in that language.",
    )
    filters["cognate_lang_codes"] = [
        lang
        for lang in queries.COGNATE_LANGS
        if queries.COGNATE_LANG_NAMES[lang] in filters["cognate_langs"]
    ]

    filters["only_content"] = st.sidebar.checkbox(
        "Content words only", value=False,
        help="Hide prepositions, conjunctions and particles.",
    )

    max_syll = int(get_browse()["syllables"].max())
    filters["max_syllables"] = st.sidebar.slider(
        "Max syllables", 1, max_syll, max_syll
    )

    filters["min_docs"] = st.sidebar.slider(
        "Appears in at least N films", 0, 26_000, 0, step=500,
        help="Contextual diversity: how many distinct films the word is in.",
    )

    anki = get_anki_words()
    if anki:
        filters["anki"] = st.sidebar.radio(
            "In Anki", ["All", "Only added", "Not added"], horizontal=True
        )
    else:
        filters["anki"] = "All"

    return filters


def filtered(filters: dict) -> pl.DataFrame:
    """Run the sidebar filters over the browse slice."""
    frame = apply_anki_flags(get_browse())
    frame = queries.filter_browse(
        frame,
        pos=filters["pos"] or None,
        cognate_langs=filters["cognate_lang_codes"] or None,
        min_docs=filters["min_docs"],
        max_syllables=filters["max_syllables"],
        only_content=filters["only_content"],
        only_anki=filters["anki"] == "Only added",
        not_anki=filters["anki"] == "Not added",
        search=filters["search"],
    )
    return frame


# ---------------------------------------------------------------------------
# Tab: Explorer
# ---------------------------------------------------------------------------

def tab_explorer() -> None:
    st.subheader("Explorer")
    filters = sidebar()

    sort_column = st.selectbox(
        "Sort by",
        [
            "rank", "ipm", "cd_score", "doc_freq", "syllables",
            "length", "lemma",
        ],
        index=0,
    )
    descending = st.checkbox(
        "Descending", value=False,
        help="On by default for numeric columns, where larger is more common.",
    )
    if sort_column in ("rank", "lemma"):
        descending = False

    frame = filtered(filters)
    frame = queries.sort_browse(frame, sort_column, descending)

    st.caption(
        f"{frame.height:,} words match "
        f"(of {data.BROWSE_SIZE:,} in the browse slice)"
    )

    st.dataframe(
        frame.select(
            "lemma", "pos", "rank", "ipm", "doc_freq", "syllables",
            "gloss_en", "is_cognate", "in_anki",
        ).head(500),
        use_container_width=True,
        height=520,
        column_config={
            "lemma": st.column_config.TextColumn("Word", width="small"),
            "pos": st.column_config.TextColumn("POS", width="small"),
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "ipm": st.column_config.NumberColumn("Per million", format="%.1f"),
            "doc_freq": st.column_config.NumberColumn("Films", format="%d"),
            "syllables": st.column_config.NumberColumn("Syll", format="%d"),
            "gloss_en": st.column_config.TextColumn("Gloss"),
            "is_cognate": st.column_config.CheckboxColumn("Cognate"),
            "in_anki": st.column_config.CheckboxColumn("In Anki"),
        },
    )


# ---------------------------------------------------------------------------
# Tab: Word insights
# ---------------------------------------------------------------------------

def tab_word() -> None:
    st.subheader("Word")

    table = get_table()
    lemma = st.text_input(
        "Russian word", placeholder="вода, делать, окно…",
        help="Inflected forms resolve to the dictionary form.",
    )
    if not lemma.strip():
        st.info("Type a Russian word to see what is known about it.")
        return

    from pymorphy3 import MorphAnalyzer

    morph = MorphAnalyzer()
    parsed = morph.parse(lemma.strip().lower())
    normal = parsed[0].normal_form if parsed else lemma.strip().lower()

    rows = table.filter(pl.col("lemma") == normal)
    if rows.height == 0:
        st.warning(f"'{normal}' is not in the table.")
        return

    row = rows.head(1).to_dicts()[0]

    # The enrichment lives in its own table; merge the one row in.
    enrichment = get_enrichment().filter(pl.col("lemma") == normal)
    if enrichment.height:
        row.update(enrichment.head(1).to_dicts()[0])

    left, right = st.columns([1, 1])

    with left:
        st.markdown(f"### {row['lemma']}")
        st.markdown(
            f"**{row['pos']}** · per million **{row['ipm']:.1f}** · "
            f"rank **{row['rank']:,}** · "
            f"in **{int(row['doc_freq']):,}** of 26,151 films"
        )
        if row.get("is_function_word"):
            st.caption("Function word — closed-class, worth learning early.")

        if row.get("gloss_en"):
            st.markdown(f"**{row['gloss_en']}**")
        if row.get("ipa"):
            st.markdown(f"`{row['ipa']}`")
        if row.get("syllables"):
            st.markdown(f"{row['syllables']} syllable(s), {row['length']} letters")

    with right:
        st.markdown("**Where the frequency comes from**")
        breakdown = queries.corpus_breakdown(row)
        total = sum(b["count"] for b in breakdown) or 1
        for item in breakdown:
            pct = 100 * item["count"] / total
            st.progress(
                min(pct / 100, 1.0),
                text=f"{item['source']}: {item['count']:,.0f} ({pct:.0f}%)",
            )

    # --- cognates ---------------------------------------------------------
    cognates = queries.cognate_rows(row.get("cognates") or [])
    if cognates:
        st.markdown("### Cognates")
        cols = st.columns(len(cognates))
        for col, cog in zip(cols, cognates):
            with col:
                st.markdown(f"**{cog['word']}**")
                st.caption(cog["lang_name"])
                if cog["gloss"]:
                    st.caption(cog["gloss"])

    # --- etymology --------------------------------------------------------
    if row.get("root") or row.get("etymology_text"):
        st.markdown("### Etymology")
        if row.get("root"):
            st.markdown(f"Root: `{row['root']}`")
        if row.get("etymology_source"):
            st.caption(f"From {row['etymology_source']}")
        if row.get("etymology_text"):
            with st.expander("Full etymology"):
                st.text(row["etymology_text"])

    # --- derivations ------------------------------------------------------
    base = row.get("base_word")
    morpheme = row.get("morpheme")
    related = row.get("related_words") or []

    if base or related:
        st.markdown("### Word family")
        if base and morpheme:
            st.markdown(f"`{row['lemma']}` = `{base}` + `{morpheme}`")
        if related:
            st.markdown("**Related:** " + ", ".join(f"`{w}`" for w in related[:20]))

    # --- examples ---------------------------------------------------------
    examples = row.get("examples") or []
    if examples:
        st.markdown("### Examples")
        for example in examples:
            st.markdown(f"> {example['ru']}")
            st.caption(example["en"])


# ---------------------------------------------------------------------------
# Tab: Morphology
# ---------------------------------------------------------------------------

def tab_morphology() -> None:
    st.subheader("Morphology")

    families = get_families()
    if families.height == 0:
        st.info("No morphology data yet — run `uv run python build.py`.")
        return

    kind = st.radio(
        "Group by",
        ["suffix", "prefix", "root"],
        horizontal=True,
    )
    label = {"suffix": "Suffix", "prefix": "Prefix", "root": "Root"}[kind]

    morphemes = get_morphemes()
    if kind == "root":
        rows = (
            families.filter(pl.col("kind") == "root")
            .with_columns(pl.col("members").list.len().alias("count"))
            .select("family", "count")
            .sort("count", descending=True)
        )
    else:
        rows = morphemes.filter(pl.col("kind") == kind).select("family", "count")

    options = {r["family"]: r["count"] for r in rows.iter_rows(named=True)}
    if not options:
        st.info(f"No {label.lower()}s found.")
        return

    top = sorted(options.items(), key=lambda kv: -kv[1])[:40]
    labels = {name: f"{name}  ({count})" for name, count in top}
    default = top[0][0]
    chosen = st.selectbox(
        label, list(labels), index=0, format_func=lambda n: labels[n]
    )

    members = queries.family_members(families, kind, chosen)
    if not members:
        st.info("No members found.")
        return

    table = get_table()
    frame = table.filter(pl.col("lemma").is_in(members)).select(
        "lemma", "pos", "rank", "ipm", "doc_freq", "gloss_en", "is_cognate"
    ).sort("rank")

    st.caption(f"{len(members)} words in this family")
    st.dataframe(
        frame,
        use_container_width=True,
        height=420,
        column_config={
            "lemma": st.column_config.TextColumn("Word", width="small"),
            "pos": st.column_config.TextColumn("POS", width="small"),
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "ipm": st.column_config.NumberColumn("Per million", format="%.1f"),
            "doc_freq": st.column_config.NumberColumn("Films", format="%d"),
            "gloss_en": st.column_config.TextColumn("Gloss"),
            "is_cognate": st.column_config.CheckboxColumn("Cognate"),
        },
    )


# ---------------------------------------------------------------------------
# Tab: Weights
# ---------------------------------------------------------------------------

def tab_weights() -> None:
    st.subheader("Weights")

    st.caption(
        "Blend the corpora differently and see the ranking change. "
        "Subtitles are the only large source of spoken dialogue, so they "
        "usually lead; the podcast is native but small."
    )

    c1, c2 = st.columns(2)
    with c1:
        w_pushkin = st.slider("Children's literature", 0.0, 1.0, 0.10, 0.05)
        w_wiki = st.slider("Wikipedia", 0.0, 1.0, 0.25, 0.05)
    with c2:
        w_subs = st.slider("Subtitles", 0.0, 1.0, 0.50, 0.05)
        w_pod = st.slider("Podcast", 0.0, 1.0, 0.15, 0.05)

    ranking = st.selectbox(
        "Ranking",
        ["blend", "frequency", "cd"],
        help=(
            "blend: average of the frequency rank and the contextual-"
            "diversity rank. frequency: raw per-million. cd: number of "
            "distinct films the word appears in."
        ),
    )
    cd_weight = st.slider(
        "Contextual diversity weight", 0.0, 1.0, 0.5, 0.05,
        disabled=ranking != "blend",
    )

    total = w_pushkin + w_wiki + w_subs + w_pod
    if total <= 0:
        st.warning("The weights sum to zero — nothing to rank with.")
        return

    apply = st.button("Apply weights", type="primary")
    if not apply and "weighted" not in st.session_state:
        st.info("Press **Apply weights** to re-rank with these values.")
        return

    if apply:
        st.session_state["weighted"] = {
            "pushkin": w_pushkin / total,
            "wikipedia": w_wiki / total,
            "opensub": w_subs / total,
            "podcast": w_pod / total,
            "ranking": ranking,
            "cd_weight": cd_weight,
        }

    settings = st.session_state["weighted"]
    st.caption(
        "Applied: "
        + ", ".join(
            f"{k} {v:.2f}"
            for k, v in settings.items()
            if k not in ("ranking", "cd_weight")
        )
        + f" · ranking {settings['ranking']}"
    )

    table = get_table()
    frame = table.select(
        "lemma", "pos", "ipm", "cd_score", "doc_freq", "rank", "cd_rank",
        "gloss_en", "is_cognate",
    ).with_columns(
        (
            pl.col("freq_pushkin") * settings["pushkin"]
            + pl.col("freq_wikipedia") * settings["wikipedia"]
            + pl.col("freq_opensub") * settings["opensub"]
            + pl.col("freq_podcast") * settings["podcast"]
        ).alias("weighted_ipm")
    )

    if settings["ranking"] == "frequency":
        frame = frame.sort("weighted_ipm", descending=True)
    elif settings["ranking"] == "cd":
        frame = frame.sort("cd_score", descending=True)
    else:
        frame = frame.with_columns(
            (
                pl.col("rank").cast(pl.Float64) * (1 - settings["cd_weight"])
                + pl.col("cd_rank").cast(pl.Float64) * settings["cd_weight"]
            ).alias("blend")
        ).sort("blend")

    frame = frame.with_row_index("new_rank", offset=1)

    top = frame.head(100)
    st.dataframe(
        top.select(
            "new_rank", "lemma", "pos", "weighted_ipm", "doc_freq", "gloss_en"
        ),
        use_container_width=True,
        height=380,
        column_config={
            "new_rank": st.column_config.NumberColumn("Rank", format="%d"),
            "lemma": st.column_config.TextColumn("Word", width="small"),
            "pos": st.column_config.TextColumn("POS", width="small"),
            "weighted_ipm": st.column_config.NumberColumn("Per million", format="%.1f"),
            "doc_freq": st.column_config.NumberColumn("Films", format="%d"),
            "gloss_en": st.column_config.TextColumn("Gloss"),
        },
    )

    # What changed relative to the stored ranking?
    moved = frame.head(200).with_columns(
        (pl.col("new_rank") - pl.col("rank")).alias("delta")
    ).filter(pl.col("delta") != 0)
    if moved.height:
        st.markdown("**Biggest movers in the top 200**")
        st.dataframe(
            moved.sort("delta").select(
                "new_rank", "lemma", "pos", "delta", "gloss_en"
            ).head(15),
            use_container_width=True,
            column_config={
                "new_rank": st.column_config.NumberColumn("New rank", format="%d"),
                "lemma": st.column_config.TextColumn("Word", width="small"),
                "pos": st.column_config.TextColumn("POS", width="small"),
                "delta": st.column_config.NumberColumn("Change", format="%+d"),
                "gloss_en": st.column_config.TextColumn("Gloss"),
            },
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("🇷🇺 Russian Frequency Dictionary")

    try:
        get_table()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    tab_explorer, tab_word, tab_morph, tab_weights = st.tabs(
        ["Explorer", "Word", "Morphology", "Weights"]
    )
    with tab_explorer:
        tab_explorer()
    with tab_word:
        tab_word()
    with tab_morph:
        tab_morphology()
    with tab_weights:
        tab_weights()


if __name__ == "__main__":
    main()
