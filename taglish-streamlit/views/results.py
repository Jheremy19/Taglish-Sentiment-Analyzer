"""Results page: summary, candidate list, charts, mentions, and the comment inspector."""
import pandas as pd
import streamlit as st

from tsa import engine, ui
from tsa.engine import KEYS, LABELS

ss = st.session_state
agg = ui.get_agg()

if agg is None:
    ui.header("Results Dashboard", "No analysis in this session yet.")
    a, b, _ = st.columns([1.2, 1.2, 3])
    if a.button("Analyze the sample dataset", type="primary"):
        ui.analyze_sample()
        st.rerun()
    b.page_link("views/upload.py", label="Upload your own data", icon=":material/upload_file:")
    st.stop()

ui.header("Results Dashboard", "Analysis Results")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows parsed", f"{agg.read:,}")
m2.metric("Text analyzed", f"{agg.analyzed:,}")
m3.metric("Media ignored", f"{agg.ignored:,}")
m4.metric("Matched to target", f"{agg.matched:,}")

left, right = st.columns([1.1, 1], gap="large")
with left:
    st.subheader("Top political personas")
    if not agg.personas:
        st.info("No comments matched your candidates or search terms.")
    for p in agg.personas:
        k, v = engine.dominant(p.dist)
        with st.container(border=True):
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.markdown(f"**{p.name}** · {p.n:,} tweets")
            a.markdown(f"{ui.DOT[k]} {LABELS[k]} ({round(v)}%) · Pos {p.dist['pos'] / p.n * 100:.0f}% · Neu {p.dist['neu'] / p.n * 100:.0f}% · Neg {p.dist['neg'] / p.n * 100:.0f}%")
            if b.button("Open", key=f"open_{p.slug}"):
                ss["cand_select"] = p.slug
                st.switch_page("views/candidate.py")
    if agg.empty:
        st.caption("No matches for: " + ", ".join(agg.empty))
    if agg.personas:
        st.markdown("**Sentiment per candidate**")
        ui.stacked_bars(agg.personas)
with right:
    st.subheader("All analyzed text")
    ui.pie(agg.dist)
    st.subheader("Language mix")
    ui.lang_bars(agg.lang)

st.subheader("Mentions per candidate")
if agg.personas:
    ui.mention_bars(agg.personas)
else:
    st.caption("No candidates matched yet.")

# ---------------------------------------------------------------- comment inspector
st.subheader("Comment inspector")
names = [p.name for p in agg.personas]
if "insp_persona_pref" in ss:
    pref = ss.pop("insp_persona_pref")
    ss["f_persona"] = pref if pref in names else "All candidates"
    ss["f_q"] = ""
    ss["f_sent"] = "All sentiment"
    ss["f_lang"] = "All languages"
f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
q = f1.text_input("Search comments", key="f_q", placeholder="Search comments", label_visibility="collapsed")
fp = f2.selectbox("Candidate", ["All candidates", *names, "No candidate"], key="f_persona", label_visibility="collapsed")
fs = f3.selectbox("Sentiment", ["All sentiment", *[LABELS[k] for k in KEYS]], key="f_sent", label_visibility="collapsed")
fl = f4.selectbox("Language", ["All languages", "Tagalog", "English", "Taglish", "Other"], key="f_lang",
                  label_visibility="collapsed")

df = agg.df
mask = pd.Series(True, index=df.index)
if fp == "No candidate":
    mask &= df["pe"].map(len) == 0
elif fp != "All candidates":
    mask &= df["pe"].map(lambda xs: fp in xs)
if fs != "All sentiment":
    mask &= df["label"] == {v: k for k, v in LABELS.items()}[fs]
if fl != "All languages":
    mask &= df["lang"] == fl
if q.strip():
    mask &= df["text"].str.contains(q.strip(), case=False, regex=False)
view = df[mask]

table = pd.DataFrame({
    "Comment": view["text"],
    "Language": view["lang"],
    "Candidate": view["pe"].map(lambda xs: ", ".join(xs) or "None"),
    "Sentiment": view["label"].map(LABELS),
    agg.models[0]: view["l1"].map(LABELS),
    agg.models[1]: view["l2"].map(LABELS),
})
ui.show_df(table, height=360)
c1, c2, c3 = st.columns([3, 1.2, 1.2])
c1.caption(f"{len(view):,} of {len(df):,} comments")
c2.download_button("Download comments (CSV)", data=table.to_csv(index=False).encode("utf-8-sig"),
                   file_name="comments.csv", mime="text/csv", disabled=view.empty)
summary = pd.DataFrame([{
    "Candidate": p.name, "Comments": p.n,
    "Positive %": round(p.dist["pos"] / p.n * 100, 1), "Neutral %": round(p.dist["neu"] / p.n * 100, 1),
    "Negative %": round(p.dist["neg"] / p.n * 100, 1), "Overall": LABELS[engine.dominant(p.dist)[0]],
    "Model agreement %": round(p.agree / p.n * 100, 1),
} for p in agg.personas])
c3.download_button("Download summary (CSV)", data=summary.to_csv(index=False).encode("utf-8-sig"),
                   file_name="candidate-summary.csv", mime="text/csv", disabled=summary.empty)

st.divider()
a, b, _ = st.columns([1.3, 1.3, 4])
a.page_link("views/upload.py", label="Analyze another dataset", icon=":material/upload_file:")
if b.button("Clear results"):
    ui.clear_analysis()
    st.rerun()
