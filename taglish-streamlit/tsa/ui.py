"""Shared Streamlit helpers: headers, charts, and access to the saved analysis."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from . import engine, sample
from .engine import KEYS, LABELS

# Mid-tone colors that keep at least 3:1 contrast on both the light and the dark background.
COLORS = {"pos": "#2fa37c", "neu": "#8a94a0", "neg": "#e0705f"}
ACCENT = "#4f8fe8"
DOMAIN = [LABELS[k] for k in KEYS]
RANGE = [COLORS[k] for k in KEYS]
DOT = {"pos": ":green[●]", "neu": ":gray[●]", "neg": ":red[●]"}


def header(title: str, sub: str = "") -> None:
    st.title(title)
    if sub:
        st.caption(sub)


def show_chart(chart: alt.Chart) -> None:
    """st.altair_chart changed its width argument across Streamlit versions."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def show_df(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def _color(title=None):
    return alt.Color("Sentiment:N", scale=alt.Scale(domain=DOMAIN, range=RANGE), legend=None)


def pie(counts: dict, height: int = 240) -> None:
    total = sum(counts.values()) or 1
    df = pd.DataFrame([{"Sentiment": LABELS[k], "Comments": counts[k], "Share": counts[k] / total, "Order": i}
                       for i, k in enumerate(KEYS) if counts[k]])
    chart = (
        alt.Chart(df).mark_arc(outerRadius=min(height / 2 - 10, 100), padAngle=0.015)
        .encode(theta=alt.Theta("Comments:Q", stack=True), color=_color(), order=alt.Order("Order:Q"),
                tooltip=["Sentiment:N", "Comments:Q", alt.Tooltip("Share:Q", format=".1%")])
        .properties(height=height)
    )
    show_chart(chart)
    legend(counts)


def legend(counts: dict) -> None:
    total = sum(counts.values()) or 1
    st.markdown("  \n".join(f"{DOT[k]} {LABELS[k]}: **{counts[k] / total * 100:.1f}%** ({counts[k]:,})" for k in KEYS))


def stacked_bars(personas) -> None:
    rows = []
    for p in personas:
        for k in KEYS:
            rows.append({"Candidate": p.name, "Sentiment": LABELS[k], "Comments": p.dist[k],
                         "Share": p.dist[k] / p.n if p.n else 0, "Order": KEYS.index(k)})
    chart = (
        alt.Chart(pd.DataFrame(rows)).mark_bar()
        .encode(y=alt.Y("Candidate:N", sort=[p.name for p in personas], title=None),
                x=alt.X("Share:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of comments"),
                color=_color(), order=alt.Order("Order:Q"),
                tooltip=["Candidate:N", "Sentiment:N", "Comments:Q", alt.Tooltip("Share:Q", format=".1%")])
        .properties(height=max(120, 34 * len(personas) + 40))
    )
    show_chart(chart)


def lang_bars(lang: dict) -> None:
    total = sum(lang.values()) or 1
    df = pd.DataFrame([{"Language": k, "Comments": v, "Share": v / total} for k, v in lang.items()])
    chart = (
        alt.Chart(df).mark_bar(color=ACCENT)
        .encode(y=alt.Y("Language:N", sort=list(lang), title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("Share:Q", axis=alt.Axis(format="%"), title="Share of comments"),
                tooltip=["Language:N", "Comments:Q", alt.Tooltip("Share:Q", format=".1%")])
        .properties(height=170)
    )
    show_chart(chart)


def keyword_bars(kw: list, limit: int = 15) -> None:
    df = pd.DataFrame(kw[:limit], columns=["Keyword", "Comments"])
    if df.empty:
        st.caption("No keywords yet.")
        return
    chart = (
        alt.Chart(df).mark_bar(color=ACCENT)
        .encode(y=alt.Y("Keyword:N", sort="-x", title=None), x=alt.X("Comments:Q", title="Comments containing the word"),
                tooltip=["Keyword:N", "Comments:Q"])
        .properties(height=max(120, 24 * len(df) + 30))
    )
    show_chart(chart)


# ------------------------------------------------------------------ saved analysis
def save_analysis(result: dict) -> None:
    ss = st.session_state
    ss["analysis"] = result
    ss["analysis_id"] = ss.get("analysis_id", 0) + 1


def get_agg():
    """Aggregated view of the analysis saved in this session, or None."""
    ss = st.session_state
    if not ss.get("analysis"):
        return None
    if ss.get("agg_id") != ss.get("analysis_id"):
        ss["agg"] = engine.aggregate(ss["analysis"])
        ss["agg_id"] = ss["analysis_id"]
    return ss["agg"]


def analyze_sample() -> None:
    personas = engine.parse_personas("cand", sample.DEFAULT_CANDIDATES, "")
    save_analysis(engine.analyze(sample.sample_rows(), personas, "cand", source="Sample dataset"))


def clear_analysis() -> None:
    for k in ("analysis", "agg", "agg_id", "cand_select"):
        st.session_state.pop(k, None)
