"""Upload page: collect files or pasted text, choose targets and models, run the analysis."""
import streamlit as st

from tsa import engine, sample, ui

ss = st.session_state
ss.setdefault("use_sample", False)
ss.setdefault("pasted", [])

ui.header("Dataset Ingestion", "Add posts, choose who to track, then run the analysis.")


@st.cache_data(show_spinner=False)
def _parse(name: str, data: bytes):
    return engine.parse_file(name, data)


@st.cache_data(show_spinner=False)
def _sample():
    return sample.sample_rows()


@st.cache_resource(show_spinner="Loading model...")
def _load_model(path: str, label_map: str, max_len: int, batch: int):
    from tsa.models import HFClassifier  # imported here so torch is only needed when used
    return HFClassifier(path, label_map, max_len, batch)


def _add_pasted():
    lines = [ln for ln in ss.get("paste_box", "").splitlines() if ln.strip()]
    if lines:
        ss.pasted.append(lines)
    ss["paste_box"] = ""


if ss.get("analysis"):
    with st.container(border=True):
        a, b = st.columns([4, 1], vertical_alignment="center")
        a.write(f"Analysis in this session: **{ss['analysis']['source'] or 'uploaded data'}** · "
                f"{len(ss['analysis']['df']):,} comments")
        b.page_link("views/results.py", label="View results", icon=":material/dashboard:")

# ---------------------------------------------------------------- sources
files = st.file_uploader("Drop .csv, .json, or .txt files", type=["csv", "json", "txt"], accept_multiple_files=True,
                         help="One post per CSV row, JSON item, or TXT line.")
c1, c2 = st.columns([1, 3])
c1.button("Load sample dataset", on_click=lambda: ss.__setitem__("use_sample", True))
with st.expander("Paste comments instead"):
    st.text_area("One comment per line", key="paste_box", height=120, label_visibility="collapsed",
                 placeholder="One comment per line")
    st.button("Add pasted comments", on_click=_add_pasted)

sources, problems = [], []
for f in files or []:
    try:
        sources.append((f.name, _parse(f.name, f.getvalue())))
    except ValueError as e:
        problems.append(f"{f.name}: {e}")
if ss.use_sample:
    sources.append(("Sample dataset", _sample()))
for i, lines in enumerate(ss.pasted):
    sources.append((f"Pasted comments {i + 1}", [{"text": ln, "date": None, "p1": None, "p2": None} for ln in lines]))
for p in problems:
    st.error(p)
if sources:
    for name, rows in sources:
        st.markdown(f"- **{name}** · {len(rows):,} rows")
    r1, r2, _ = st.columns([1, 1, 4])
    if ss.use_sample:
        r1.button("Remove sample", on_click=lambda: ss.__setitem__("use_sample", False))
    if ss.pasted:
        r2.button("Clear pasted", on_click=lambda: ss.__setitem__("pasted", []))

# ---------------------------------------------------------------- targets
st.subheader("Target", divider="gray")
mode_label = st.radio("Target mode", ["Candidate list", "Custom search terms"], horizontal=True,
                      label_visibility="collapsed")
mode = "cand" if mode_label == "Candidate list" else "terms"
if mode == "cand":
    cand_text = st.text_area("One candidate per line: Name | alias, @handle, #hashtag | Full name / party (optional)",
                             value=sample.DEFAULT_CANDIDATES, height=180, key="cands")
    terms_text = ""
else:
    terms_text = st.text_input("Search terms or hashtags, separated by commas. Only comments containing a term are analyzed.",
                               value="#Halalan2026, economy, jobs, transportation", key="terms")
    cand_text = ""

# ---------------------------------------------------------------- models
with st.expander("Sentiment models"):
    model_choice = st.radio("Scorers", ["Built-in rule-based scorers", "Hugging Face models"], horizontal=True,
                            help="The built-in scorers are word-list stand-ins. Use Hugging Face models to run your "
                                 "fine-tuned checkpoints. If your file already has prediction columns, those win.")
    m1_path = m1_map = m2_path = m2_map = ""
    max_len, batch = 128, 32
    if model_choice == "Hugging Face models":
        st.caption("Needs `pip install -r requirements-models.txt`. Use the folder you saved with "
                   "`trainer.save_model()` or a Hugging Face Hub id.")
        ca, cb = st.columns(2)
        m1_path = ca.text_input("Model 1 folder or Hub id", placeholder=r"C:\models\roberta-tagalog-sentiment")
        m1_map = ca.text_input("Model 1 label map (optional)", placeholder="LABEL_0=negative, LABEL_1=positive")
        m2_path = cb.text_input("Model 2 folder or Hub id", placeholder=r"C:\models\xlm-roberta-sentiment")
        m2_map = cb.text_input("Model 2 label map (optional)", placeholder="LABEL_0=negative, LABEL_1=positive")
        max_len = st.number_input("Max tokens per comment", 32, 512, 128, step=16)
        batch = st.number_input("Batch size", 1, 256, 32)
    st.caption("Prediction columns in a CSV or JSON, named like `roberta_tagalog` and `xlm_roberta` with "
               "positive, neutral, or negative labels, are used instead of either option. See the Methodology page.")

# ---------------------------------------------------------------- run
if st.button("Run analysis", type="primary"):
    personas = engine.parse_personas(mode, cand_text, terms_text)
    rows = [r for _, rs in sources for r in rs]
    if not rows:
        st.error("Add a dataset first: drop a file, paste comments, or load the sample.")
    elif not personas:
        st.error("Enter at least one search term." if mode == "terms" else "Add at least one candidate.")
    elif model_choice == "Hugging Face models" and not (m1_path.strip() and m2_path.strip()):
        st.error("Enter both model folders or Hub ids, or switch back to the built-in scorers.")
    else:
        bar = st.progress(0.0, text="Processing text rows...")
        try:
            models = (None, None)
            if model_choice == "Hugging Face models":
                models = (_load_model(m1_path.strip(), m1_map, int(max_len), int(batch)),
                          _load_model(m2_path.strip(), m2_map, int(max_len), int(batch)))
            result = engine.analyze(rows, personas, mode, models[0], models[1],
                                    progress=lambda f, t: bar.progress(min(f, 1.0), text=t),
                                    source=", ".join(n for n, _ in sources))
        except (ImportError, ValueError, OSError) as e:
            bar.empty()
            st.error(f"Could not run the analysis: {e}")
        else:
            ui.save_analysis(result)
            ss.pop("cand_select", None)
            st.switch_page("views/results.py")

st.caption("Sentiment comes from two built-in rule-based scorers unless you choose models or supply prediction "
           "columns. Sample data is synthetic.")
