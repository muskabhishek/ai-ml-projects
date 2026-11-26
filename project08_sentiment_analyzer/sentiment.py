"""
Project 8: Review Sentiment Analyzer using a pre-trained Transformer (RoBERTa).

Model: cardiffnlp/twitter-roberta-base-sentiment-latest
       (trained on ~124M tweets, 3 classes: negative / neutral / positive)
Run:   python sentiment.py                       -> analyzes data/sample_reviews.csv
       python sentiment.py my_reviews.csv        -> any CSV with a 'review' column
"""

import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SAMPLE = Path(__file__).parent / "data" / "sample_reviews.csv"


@lru_cache(maxsize=1)
def get_classifier():
    """Load the model once (first run downloads ~500 MB to the Hugging Face cache)."""
    return pipeline("sentiment-analysis", model=MODEL_NAME, top_k=None, truncation=True)


def analyze(texts: list[str]) -> pd.DataFrame:
    """Return label, confidence and all 3 class scores for each text."""
    outputs = get_classifier()(texts, batch_size=16)
    rows = []
    for text, scores in zip(texts, outputs):
        probs = {s["label"]: s["score"] for s in scores}
        label = max(probs, key=probs.get)
        rows.append(
            {
                "review": text,
                "sentiment": label,
                "confidence": round(probs[label], 3),
                "positive": round(probs.get("positive", 0), 3),
                "neutral": round(probs.get("neutral", 0), 3),
                "negative": round(probs.get("negative", 0), 3),
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    counts = df["sentiment"].value_counts(normalize=True)
    # Net sentiment score: % positive minus % negative (range -100 to +100)
    net = float(counts.get("positive", 0) - counts.get("negative", 0)) * 100
    return {"total": len(df), "distribution": counts.round(3).to_dict(), "net_score": round(net, 1)}


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SAMPLE
    reviews = pd.read_csv(path)["review"].astype(str).tolist()
    result = analyze(reviews)
    pd.set_option("display.max_colwidth", 60)
    print(result[["review", "sentiment", "confidence"]].to_string(index=False))
    print("\nSummary:", summarize(result))
    out = path.with_name(path.stem + "_scored.csv")
    result.to_csv(out, index=False)
    print(f"Saved results to {out}")
