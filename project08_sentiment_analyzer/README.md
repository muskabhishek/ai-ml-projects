# Project 8: Review Sentiment Analyzer (Transformers)

Classifies product reviews as **positive / neutral / negative** with a pre-trained **RoBERTa** transformer from Hugging Face. Comes with a Gradio web UI.

## Features
- Hugging Face `pipeline` using `cardiffnlp/twitter-roberta-base-sentiment-latest`.
- Gives probabilities for all 3 classes, not just one label.
- Batch CSV analysis with a **Net Sentiment Score** (% positive − % negative).
- Gradio app with a single-review tab and a batch-upload tab.

## Run
```bash
python sentiment.py   # analyzes data/sample_reviews.csv (first run downloads the model, ~500 MB)
python app.py         # web UI at http://127.0.0.1:7860
```
