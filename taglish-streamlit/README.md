# Taglish Sentiment Analyzer (Streamlit)

Upload Tagalog, English, and Taglish social media posts and see sentiment toward political candidates. Pages: Upload, Results, Candidate, Methodology.

## Run it (Windows PowerShell)

    cd path\to\taglish-streamlit
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Streamlit opens http://localhost:8501. On the Upload page, click "Load sample dataset", then "Run analysis".

Needs Python 3.10 or newer. If PowerShell blocks `activate`, run `Set-ExecutionPolicy -Scope Process Bypass` first.

## Folder layout

    app.py                  entry point and page navigation
    views/                  one file per page (upload, results, candidate, methodology)
    tsa/engine.py           parsing, cleaning, language detection, scorers, matching, aggregation
    tsa/models.py           optional Hugging Face predictor
    tsa/sample.py           synthetic sample dataset
    tsa/ui.py               charts and helpers shared by the pages
    data/                   sample-tweets.csv and format-example.csv
    tests/test_engine.py    unit tests (python -m pytest)
    .streamlit/config.toml  theme
    requirements.txt        app dependencies
    requirements-models.txt extra packages for running your own models

## Where sentiment labels come from

Per comment, the app uses the first source that applies:

1. Prediction columns in the file, named like `roberta_tagalog` and `xlm_roberta`, holding positive, neutral, or negative. See `data/format-example.csv`.
2. Hugging Face models chosen on the Upload page (Sentiment models).
3. Built-in rule-based scorers. These are stand-ins, not the thesis models.

## Running your fine-tuned models

    pip install -r requirements-models.txt

On the Upload page, open "Sentiment models", choose Hugging Face models, and enter the folder of each checkpoint (the one saved with `trainer.save_model()`, which holds `config.json`, the weights, and the tokenizer files). If the model's labels are named `LABEL_0`, `LABEL_1`, fill the label map, for example `LABEL_0=negative, LABEL_1=positive`. A binary model simply produces no Neutral results.

Running transformers on thousands of comments is slow on a CPU. For large datasets, run the models once in a notebook, save the predictions as columns in a CSV, and upload that file instead.

## Share it

- Same Wi-Fi: `streamlit run app.py --server.address 0.0.0.0`, then share `http://<your-ip>:8501`.
- Anywhere, while your laptop is on: `cloudflared tunnel --url http://localhost:8501`.
- Permanent link: push this folder to GitHub and deploy it free on Streamlit Community Cloud (share.streamlit.io), main file `app.py`. The free tier has limited memory, so use prediction columns instead of loading models there.

## Notes

- Uploaded data and results live in memory for the session. Refreshing the browser tab starts a new session.
- Sample data is synthetic.
- Run the tests with `python -m pytest`.
