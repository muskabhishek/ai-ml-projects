"""
Project 3: SMS Spam Detector - training script.

Steps: download data -> clean text (regex) -> TF-IDF -> compare 2 models -> save the best.
Run:   python train.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from text_utils import clean_text

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "sms_spam.tsv"
MODEL_PATH = BASE / "models" / "spam_model.joblib"


def load_data() -> pd.DataFrame:
    """Load the UCI SMS Spam Collection (5,572 messages). Downloads once, then uses the local copy."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        print("Downloading dataset...")
        pd.read_csv(DATA_URL, sep="\t", header=None, names=["label", "message"]).to_csv(
            DATA_PATH, sep="\t", index=False
        )
    return pd.read_csv(DATA_PATH, sep="\t")


def build_pipeline(model) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2)),
            ("clf", model),
        ]
    )


def main() -> None:
    df = load_data()
    df["target"] = (df["label"] == "spam").astype(int)
    print(f"Dataset: {len(df)} messages | spam ratio: {df['target'].mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
    )

    candidates = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=10, class_weight="balanced"),
    }

    best_name, best_pipe, best_f1 = None, None, -1.0
    for name, model in candidates.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        f1 = f1_score(y_test, pipe.predict(X_test))
        print(f"{name:<20} F1 (spam) = {f1:.3f}")
        if f1 > best_f1:
            best_name, best_pipe, best_f1 = name, pipe, f1

    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, best_pipe.predict(X_test), target_names=["ham", "spam"]))

    ConfusionMatrixDisplay.from_estimator(
        best_pipe, X_test, y_test, display_labels=["ham", "spam"], cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {best_name}")
    plt.savefig(BASE / "confusion_matrix.png", dpi=120, bbox_inches="tight")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": best_pipe, "name": best_name}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
