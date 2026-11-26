"""Text cleaning shared by train.py and app.py (kept in its own module so the saved model can be loaded anywhere)."""

import re


def clean_text(text: str) -> str:
    """Normalize text so the model learns patterns instead of exact values."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\b\d{10,}\b", " phonetoken ", text)
    text = re.sub(r"[£$€]\s?\d+|\d+\s?(?:rs|inr)\b", " moneytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
