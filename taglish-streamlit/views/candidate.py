"""Candidate page: one candidate's summary, model breakdown, keywords, samples, and chart."""
import pandas as pd
import streamlit as st

from tsa import engine, ui
from tsa.engine import KEYS, LABELS

ss = st.session_state
agg = ui.get_agg()

if agg is None or not agg.personas:
    ui.header("Candidate", "There is no saved analysis with matched candidates in this session.")
    st.page_link("views/upload.py", label="Go to Upload", icon=":material/upload_file:")
    st.stop()

by_slug = {p.slug: p for p in agg.personas}
slugs = list(by_slug)
if "cand_select" not in ss:
    ss["cand_select"] = st.query_params.get("candidate", slugs[0])
if ss["cand_select"] not in by_slug:
    ss["cand_select"] = slugs[0]

sel = st.selectbox("Candidate", slugs, key="cand_select", format_func=lambda s: by_slug[s].name)
st.query_params["candidate"] = sel
p = by_slug[sel]
i = slugs.index(sel)
n = p.n

ui.header(p.name, f"{p.note or 'No full name or party provided'} · {engine.range_text(p.dmin, p.dmax)}")
k, v = engine.dominant(p.dist)
m1, m2, m3 = st.columns(3)
m1.metric("Overall sentiment", LABELS[k])
m1.caption(f"{v:.0f}% of this candidate's comments")
m2.metric("Tweets analyzed", f"{n:,}")
m3.metric("Model agreement", f"{p.agree / n * 100:.1f}%")
m3.caption("Comments both models labeled the same")

left, right = st.columns([1.3, 1], gap="large")
with left:
    st.markdown("**Model breakdown**")
    rows = []
    for name, c in zip(agg.models, (p.m1, p.m2)):
        top, share = engine.dominant(c)
        rows.append({"Model": name, "Top label": f"{LABELS[top]} ({share:.1f}%)",
                     "Pos / Neu / Neg %": " / ".join(f"{c[x] / n * 100:.1f}" for x in KEYS)})
    ui.show_df(pd.DataFrame(rows))
    if not agg.from_file:
        st.caption("Built-in rule-based scorers. Choose Hugging Face models on the Upload page, or add prediction "
                   "columns to your file, to report your own models here.")

    st.markdown("**Top keywords**")
    st.markdown(" ".join(f"`{w}`" for w in p.kw_top) or "_none recurring_")

    st.markdown("**Sample tweets**")
    for label, items, box in (("Positive", p.pos_samples, st.success), ("Negative", p.neg_samples, st.error)):
        if items:
            for t in items:
                box(f"**{label}:** “{t if len(t) <= 220 else t[:217] + '...'}”")
        else:
            st.info(f"**{label}:** none for this candidate.")
with right:
    st.markdown("**Chart**")
    ui.pie(p.dist)
    st.markdown(f"### {p.name}")


def _go(slug: str):
    ss["cand_select"] = slug


def _view_comments():
    ss["insp_persona_pref"] = p.name


st.divider()
a, b, c, d = st.columns([1, 1.4, 1, 1])
if i > 0:
    a.button(f"‹ {by_slug[slugs[i - 1]].name}", on_click=_go, args=(slugs[i - 1],))
if i < len(slugs) - 1:
    d.button(f"{by_slug[slugs[i + 1]].name} ›", on_click=_go, args=(slugs[i + 1],))
if b.button("View these comments"):
    _view_comments()
    st.switch_page("views/results.py")
c.page_link("views/results.py", label="Back to results", icon=":material/dashboard:")
