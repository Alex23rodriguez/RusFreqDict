"""Russian frequency dictionary -- interactive dashboard.

Run with:

    uv run streamlit run dashboard/app.py

Four tabs:

* **Explorer** -- browse the top 5,000 words of every source, filter and sort
* **Word** -- everything known about one word
* **Morphology** -- suffix, prefix and root families
* **Weights** -- try different corpus weightings and see the ranking change
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import data, queries  # noqa: E402
from spelling import everyday  # noqa: E402

st.set_page_config(
    page_title="Russian Frequency Dictionary",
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
    """The words in the top 5,000 of at least one source."""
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


# The list is refreshed on a timer (scripts/sync_anki_words.py), so it must not
# be cached for the life of the process.
@st.cache_data(show_spinner=False, ttl=60)
def get_anki_words() -> frozenset[str]:
    return frozenset(data.with_base_forms(data.load_anki_words()))


def apply_anki_flags(frame: pl.DataFrame) -> pl.DataFrame:
    """Mark the words already in the user's Anki collection."""
    marked = get_anki_words()
    if not marked:
        return frame.with_columns(pl.lit(False).alias("in_anki"))
    return frame.with_columns(
        pl.col("lemma").is_in(list(marked)).alias("in_anki")
    )


def apply_known_flags(frame: pl.DataFrame) -> pl.DataFrame:
    """Mark the words the user has ticked off as known.

    The state lives in its own SQLite store, so it is read fresh on every
    rerun rather than baked into the cached table.
    """
    known = data.load_known_words()
    if not known:
        return frame.with_columns(pl.lit(False).alias("known"))
    return frame.with_columns(
        pl.col("lemma").is_in(list(known)).alias("known")
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar() -> dict:
    """The filter sidebar, shared by the Explorer and Known tabs.

    Streamlit renders every tab on every rerun, so calling this twice in a
    run would create two widgets with the same key and raise. The filters
    are therefore built once per run and cached in session_state, and the
    second caller gets the same dictionary.
    """
    cached = st.session_state.get("_filters")
    if cached is not None:
        return cached

    st.sidebar.header("Filters")

    filters: dict = {}

    filters["search"] = st.sidebar.text_input(
        "Search",
        key="search",
        placeholder="Russian or English substring",
        help="Matches the Russian lemma or the English gloss.",
    )

    filters["min_rank"] = int(st.sidebar.number_input(
        "Start from rank", min_value=1,
        max_value=int(get_browse()["rank"].max()), value=1,
        step=100, key="min_rank",
        help="Skip the more common words. 1 is the most common word, so "
             "5000 hides the 4,999 words above it.",
    ))

    all_pos = sorted(get_browse()["pos"].unique().to_list())
    filters["pos"] = st.sidebar.multiselect(
        "Part of speech", all_pos, key="pos", default=[]
    )

    filters["cognate_langs"] = st.sidebar.multiselect(
        "Cognate with",
        [queries.COGNATE_LANG_NAMES[lang] for lang in queries.COGNATE_LANGS],
        key="cognate_langs",
        default=[],
        help="Words that share a root with a word in that language.",
    )
    filters["cognate_lang_codes"] = [
        lang
        for lang in queries.COGNATE_LANGS
        if queries.COGNATE_LANG_NAMES[lang] in filters["cognate_langs"]
    ]

    filters["only_content"] = st.sidebar.checkbox(
        "Content words only", key="only_content", value=False,
        help="Hide prepositions, conjunctions and particles.",
    )

    max_syll = int(get_browse()["syllables"].max())
    filters["max_syllables"] = st.sidebar.slider(
        "Max syllables", 1, max_syll, max_syll, key="max_syllables")

    filters["min_docs"] = st.sidebar.slider(
        "Appears in at least N films", 0, 26_000, 0, key="min_docs", step=500,
        help="Contextual diversity: how many distinct films the word is in.",
    )

    anki = get_anki_words()
    if anki:
        filters["anki"] = st.sidebar.radio(
            "In Anki", ["All", "Only added", "Not added"],
            key="anki", horizontal=True,
        )
    else:
        filters["anki"] = "All"

    filters["known"] = st.sidebar.radio(
        "Known", ["All", "Known", "Not known"],
        key="known", horizontal=True,
    )

    st.session_state["_filters"] = filters
    return filters


def filtered(filters: dict) -> pl.DataFrame:
    """Run the sidebar filters over the browse slice."""
    frame = apply_anki_flags(get_browse())
    frame = apply_known_flags(frame)
    frame = queries.filter_browse(
        frame,
        pos=filters["pos"] or None,
        cognate_langs=filters["cognate_lang_codes"] or None,
        min_docs=filters["min_docs"],
        min_rank=filters["min_rank"],
        max_syllables=filters["max_syllables"],
        only_content=filters["only_content"],
        only_anki=filters["anki"] == "Only added",
        not_anki=filters["anki"] == "Not added",
        only_known=filters.get("known") == "Known",
        not_known=filters.get("known") == "Not known",
        search=filters["search"],
    )
    return frame


# ---------------------------------------------------------------------------
# Marking words as known
#
# Everything here runs in widget callbacks, which Streamlit calls before the
# rerun, so every tab already shows the new state. Callbacks are given words,
# never row numbers: marking a word can remove it from the filtered list, and
# a remembered row number would then point at its neighbour.
# ---------------------------------------------------------------------------

def _set_known(lemmas: list[str], known: bool) -> None:
    from dashboard.known import KnownStore

    KnownStore().set(lemmas, known=known)
    # The Known tab edits a snapshot; have it take a fresh one.
    st.session_state.pop("_known_snapshot", None)
    _reset_explorer_selection()
    what = lemmas[0] if len(lemmas) == 1 else f"{len(lemmas)} words"
    st.toast(f"{what}: {'known' if known else 'not known'}")


def _reset_explorer_selection() -> None:
    """Deselect the Explorer rows if marking words removes rows from it.

    The selection is by row, so it would slide onto other words. A new widget
    key starts with nothing selected.
    """
    if st.session_state.get("known", "All") != "All":
        st.session_state["_explorer_version"] = (
            st.session_state.get("_explorer_version", 0) + 1
        )


def _known_buttons(lemmas: list[str]) -> None:
    """Buttons that mark the words selected in the Explorer."""
    left, right, note = st.columns([1, 1, 3], vertical_alignment="center")
    left.button(
        "Mark as known", key="mark_known", disabled=not lemmas,
        on_click=_set_known, args=(lemmas, True), width="stretch",
    )
    right.button(
        "Mark as not known", key="mark_not_known", disabled=not lemmas,
        on_click=_set_known, args=(lemmas, False), width="stretch",
    )
    if not lemmas:
        note.caption("Select one or more rows to mark them.")
    elif len(lemmas) == 1:
        note.caption(f"**{lemmas[0]}** selected. The **Word** tab has the details.")
    else:
        note.caption(f"{len(lemmas)} words selected.")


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
    # "Ascending" rather than "Descending": for a rank column, ascending
    # *is* "most common first", and for a numeric column the interesting
    # default is descending -- larger ipm, more films, more syllables.
    # A single checkbox cannot have two defaults, so the direction is
    # resolved per column here.
    ascending = st.checkbox(
        "Ascending", value=False,
        help="Rank and word are always most-common-first. "
             "Everything else defaults to largest-first.",
    )
    if sort_column in ("rank", "lemma"):
        descending = False
    else:
        descending = not ascending

    frame = filtered(filters)
    frame = queries.sort_browse(frame, sort_column, descending)

    st.caption(
        f"{frame.height:,} words match "
        f"(of {get_browse().height:,} in the top {data.TOP_PER_SOURCE:,} "
        "of at least one source)"
    )

    # The cognate column names the languages rather than showing five
    # separate checkboxes, so it stays readable in the table.
    frame = queries.cognate_label(frame)

    # The selection is by row, so it only means something for these exact rows:
    # changing a filter or the order has to clear it.
    view = zlib.crc32(repr((sorted(filters.items()), sort_column, descending)).encode())
    table_key = f"explorer_{st.session_state.get('_explorer_version', 0)}_{view}"
    st.session_state["_explorer_key"] = table_key
    selected = _selected_words(frame, table_key)
    _known_buttons(selected)

    # Selecting a row fills the Word tab with it. Streamlit's dataframe
    # needs `on_select="rerun"` for a row selection to be reported at all;
    # without it the table is read-only.
    st.dataframe(
        frame.select(
            "lemma", "pos", "rank", "ipm", "doc_freq", "syllables",
            "gloss_en", "cognate", "in_anki", "known",
        ),
        width="stretch",
        height=520,
        on_select="rerun",
        selection_mode="multi-row",
        key=table_key,
        column_config={
            "lemma": st.column_config.TextColumn("Word", width="small"),
            "pos": st.column_config.TextColumn("POS", width="small"),
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "ipm": st.column_config.NumberColumn("Per million", format="%.1f"),
            "doc_freq": st.column_config.NumberColumn("Films", format="%d"),
            "syllables": st.column_config.NumberColumn("Syll", format="%d"),
            "gloss_en": st.column_config.TextColumn("Gloss"),
            "cognate": st.column_config.TextColumn(
                "Cognate", width="small",
                help="Languages this word has a cognate in: "
                     "en, es, fr, de, it.",
            ),
            "in_anki": st.column_config.CheckboxColumn("In Anki"),
            "known": st.column_config.CheckboxColumn(
                "Known",
                help="Select rows and use the buttons above to change this.",
            ),
        },
    )

    # A selected row writes the word into the shared session state, which the
    # Word tab then picks up. The Word tab lives in a different tab of the
    # same page, so the two communicate through session_state rather than
    # through a return value.
    # Only a new selection counts, so that a word typed there is not replaced.
    if selected != st.session_state.get("_last_selected"):
        st.session_state["_last_selected"] = selected
        if len(selected) == 1:
            st.session_state["selected_word"] = selected[0]


def tab_known() -> None:
    """Let the user tick words off as known.

    This is a separate tab rather than a widget below the Explorer table
    because st.data_editor -- the only editable table Streamlit has -- does
    not support row selection, so it cannot replace the Explorer table
    without breaking the row click that feeds the Word tab. Putting the
    editor in its own tab keeps both working.

    The editor is given a snapshot of the list that only changes when the
    filters do. Its ticks are stored by row, so rows must not move under it;
    this also keeps the scroll position, and leaves a word you just ticked in
    view under the "Not known" filter in case it was a mistake.
    """
    st.subheader("Known")

    filters = sidebar()
    signature = repr(sorted(filters.items()))
    snapshot = st.session_state.get("_known_snapshot")
    if snapshot is None or snapshot["signature"] != signature:
        version = st.session_state.get("_known_version", 0) + 1
        st.session_state["_known_version"] = version
        snapshot = {
            "signature": signature,
            "key": f"known_editor_{version}",
            "frame": queries.sort_browse(filtered(filters), "rank", False),
        }
        st.session_state["_known_snapshot"] = snapshot
    frame = snapshot["frame"]

    if frame.height == 0:
        st.caption("No words match the filters.")
        return

    # The editor works on a bounded slice: a data_editor over every row
    # is unusable in the browser, and the words worth ticking are the
    # common ones near the top.
    EDIT_LIMIT = 300
    shown = frame.head(EDIT_LIMIT)
    if frame.height > EDIT_LIMIT:
        st.caption(
            f"Showing the first {EDIT_LIMIT:,} of {frame.height:,} matching words. "
            "Use **Start from rank** or the other filters to reach the rest."
        )

    st.data_editor(
        shown.select("lemma", "known").to_pandas(),
        disabled=["lemma"],
        hide_index=True,
        key=snapshot["key"],
        on_change=_save_known_edits,
        args=(
            snapshot["key"],
            shown.get_column("lemma").to_list(),
            shown.get_column("known").to_list(),
        ),
        column_config={
            "lemma": st.column_config.TextColumn("Word", width="medium"),
            "known": st.column_config.CheckboxColumn(
                "Known", help="Tick a word off as you learn it."
            ),
        },
    )


def _save_known_edits(key: str, lemmas: list[str], original: list[bool]) -> None:
    """Save the ticks made in the Known tab.

    ``lemmas`` and ``original`` are the rows the editor was created with. It
    reports every row that differs from them, so a row that was edited and then
    put back is simply missing from the report. Those rows are found by
    comparing with the previous report.
    """
    from dashboard.known import KnownStore

    edits = {
        int(row): change["known"]
        for row, change in st.session_state[key]["edited_rows"].items()
        if change.get("known") is not None
    }
    previous_key = f"_{key}_edits"
    previous = st.session_state.get(previous_key, {})
    st.session_state[previous_key] = edits

    store = KnownStore()
    _reset_explorer_selection()
    for row in edits.keys() | previous.keys():
        known = edits.get(row, original[row])
        if known != previous.get(row, original[row]):
            store.set([lemmas[row]], known=known)


def _selected_words(frame: pl.DataFrame, key: str) -> list[str]:
    """The words in the selected Explorer rows.

    Read from the widget's session state, so that the buttons above the table
    can use it before the table itself is drawn. The rows are indices into the
    frame that was passed to st.dataframe, so they are mapped back to lemmas.
    """
    state = st.session_state.get(key)
    rows = ((state or {}).get("selection") or {}).get("rows") or []
    lemmas = frame.get_column("lemma")
    return [str(lemmas[row]) for row in rows if row < frame.height]


# ---------------------------------------------------------------------------
# Tab: Word insights
# ---------------------------------------------------------------------------

def _toggle_word(lemma: str) -> None:
    _set_known([lemma], st.session_state[f"word_known_{lemma}"])


def tab_word() -> None:
    st.subheader("Word")

    table = get_table()

    # A row clicked in the Explorer tab becomes the query here. The text
    # input is keyed, so its value has to be set through session_state
    # before the widget is created -- writing to it after the fact raises
    # a StreamlitAPIException.
    picked = st.session_state.pop("selected_word", None)
    if picked:
        st.session_state["word_query"] = picked

    lemma = st.text_input(
        "Russian word", key="word_query", placeholder="вода, делать, окно…",
        help="Inflected forms resolve to the dictionary form. "
             "Click a row in the Explorer to fill this in.",
    )
    if not lemma.strip():
        st.info("Type a Russian word, or click a row in the Explorer tab.")
        return

    from pymorphy3 import MorphAnalyzer

    morph = MorphAnalyzer()
    parsed = morph.parse(lemma.strip().lower())
    normal = everyday(parsed[0].normal_form) if parsed else lemma.strip().lower()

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
        # Set on every run, since the word may have been marked in another tab.
        toggle_key = f"word_known_{normal}"
        st.session_state[toggle_key] = normal in data.load_known_words()
        st.toggle(
            "Known", key=toggle_key,
            on_change=_toggle_word, args=(normal,),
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
        key="morph_group",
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
        width="stretch",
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
        w_pushkin = st.slider("Children's literature", 0.0, 1.0, 0.10, 0.05, key="w_pushkin")
        w_wiki = st.slider("Wikipedia", 0.0, 1.0, 0.25, 0.05, key="w_wiki")
    with c2:
        w_subs = st.slider("Subtitles", 0.0, 1.0, 0.50, 0.05, key="w_subs")
        w_pod = st.slider("Podcast", 0.0, 1.0, 0.15, 0.05, key="w_pod")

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
        key="w_cd", disabled=ranking != "blend",
    )

    total = w_pushkin + w_wiki + w_subs + w_pod
    if total <= 0:
        st.warning("The weights sum to zero — nothing to rank with.")
        return

    apply = st.button("Apply weights", key="apply_weights", type="primary")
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
    frame = queries.rerank(
        table,
        weights={
            "pushkin": settings["pushkin"],
            "wikipedia": settings["wikipedia"],
            "opensub": settings["opensub"],
            "podcast": settings["podcast"],
        },
        ranking=settings["ranking"],
        cd_weight=settings["cd_weight"],
    )

    top = frame.head(100)
    st.dataframe(
        top.select(
            "new_rank", "lemma", "pos", "weighted_ipm", "doc_freq", "gloss_en"
        ),
        width="stretch",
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
            width="stretch",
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
    st.title("Russian Frequency Dictionary")

    try:
        get_table()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    # The filter sidebar is built once per run and shared by the tabs that
    # use it (see sidebar()). The cache has to be cleared at the start of
    # every run, otherwise it would hold the values from the previous run
    # and a changed widget would have no effect.
    st.session_state.pop("_filters", None)

    explorer, word, known, morph, weights = st.tabs(
        ["Explorer", "Word", "Known", "Morphology", "Weights"]
    )
    with explorer:
        tab_explorer()
    with word:
        tab_word()
    with known:
        tab_known()
    with morph:
        tab_morphology()
    with weights:
        tab_weights()


if __name__ == "__main__":
    main()
