"""Taglish Sentiment Analyzer: Streamlit entry point.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Taglish Sentiment Analyzer", page_icon=":material/bar_chart:", layout="wide")

pages = [
    st.Page("views/upload.py", title="Upload", icon=":material/upload_file:", default=True),
    st.Page("views/results.py", title="Results", icon=":material/dashboard:"),
    st.Page("views/candidate.py", title="Candidate", icon=":material/person:"),
    st.Page("views/methodology.py", title="Methodology", icon=":material/menu_book:"),
]
nav = st.navigation(pages)
st.sidebar.caption("Light or dark mode: top-right menu (⋮), then Settings, then Theme.")
nav.run()
