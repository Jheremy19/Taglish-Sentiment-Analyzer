"""Methodology page."""
import streamlit as st

from tsa import ui

ui.header("Methodology", "What happens between upload and the Results page, and how to read the numbers.")

st.subheader("Pipeline")
st.markdown(
    """
1. **Ingest.** Each CSV row, JSON item, or TXT line is one post. Several files can be combined in one run.
2. **Clean.** Empty rows, media placeholders such as `[image]` and `<Media omitted>`, URL-only posts, and rows
   with no letters (emoji or numbers only) are ignored and counted. URLs and the `RT @user:` prefix are removed
   from the rest.
3. **Detect language.** Common Tagalog and English function words are counted. A comment is Tagalog above 75%
   Tagalog words, English below 25%, and Taglish in between. Comments with none of those words are labeled Other.
4. **Score sentiment.** Two models each label every comment Positive, Neutral, or Negative. See below.
5. **Match targets.** A comment belongs to a candidate when it contains the candidate's name, an alias, a handle,
   or a hashtag as a whole word. One comment can match several candidates. In custom search mode, comments with
   no matching term are dropped.
6. **Aggregate.** Counts, keywords, and samples are computed per candidate and for the whole dataset.
"""
)

st.subheader("Accepted files")
st.markdown(
    """
| Format | What the app looks for |
|---|---|
| `.csv` | A header row. The text column is named `text`, `comment`, `tweet`, `content`, `body`, `message`, or `post`. If none match, the column with the longest text is used. Comma, tab, semicolon, and pipe separators are detected. |
| `.json` | A list of strings or objects, or an object holding such a list under `data`, `tweets`, `comments`, `items`, `results`, or `posts`. |
| `.txt` | One comment per line. Blank lines are skipped. |
| Date (optional) | A column or key named `created_at`, `date`, `timestamp`, `time`, or `datetime`. It feeds the date range on each candidate. |
| Predictions (optional) | Columns such as `roberta_tagalog` and `xlm_roberta` holding `positive`, `neutral`, or `negative` (also `pos`/`neu`/`neg` or `1`/`0`/`-1`). |
"""
)

st.subheader("Where the sentiment labels come from")
st.markdown(
    """
The app uses the first source that applies, comment by comment:

1. **Prediction columns in your file.** Used as given. The Candidate page names the models RoBERTa-Tagalog and
   XLM-RoBERTa.
2. **Hugging Face models** chosen on the Upload page. The app loads your fine-tuned checkpoints and labels each
   comment with the model's top class. The score is P(positive) minus P(negative).
3. **Built-in rule-based scorers.** The first is a Tagalog-weighted word list. The second is a multilingual word
   list that also handles negation (*hindi maganda*), intensifiers (*sobrang*), and common emoji. They are
   stand-ins and are much weaker than fine-tuned transformers, so they miss sarcasm and unusual spellings.
"""
)

st.subheader("Reading the numbers")
st.markdown(
    """
- **Final label.** If both models give the same label, that label is used. Otherwise the average of the two
  scores decides, with a neutral band of ±0.2.
- **Overall sentiment.** The most common final label among a candidate's comments, with its share of those comments.
- **Model agreement.** The share of a candidate's comments that both models labeled the same way.
- **Model breakdown.** The label mix from each model on its own, with the most common label first.
- **Keywords.** The words that appear in the most comments, after removing stop words and the candidate's own name.
"""
)

st.subheader("Privacy")
st.markdown(
    "Files are processed by the computer running this app and held in memory for your session. "
    "Nothing is saved to disk, and results are cleared when the session ends or you press Clear results."
)

st.subheader("Limits")
st.markdown(
    "Sentiment is measured on the comment, not toward the candidate who is named, and a comment that mentions two "
    "candidates counts for both. Evaluation metrics such as precision, recall, and F1 need labeled test data and "
    "are not computed here."
)
