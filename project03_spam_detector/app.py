"""
Streamlit web app for the spam detector.
Run:  streamlit run app.py      (run train.py first)
"""

import sys
from pathlib import Path

import joblib
import streamlit as st

sys.path.append(str(Path(__file__).parent))
import text_utils  # noqa: E402,F401  (needed so joblib can find clean_text when loading)

MODEL_PATH = Path(__file__).parent / "models" / "spam_model.joblib"

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")
st.title("📩 SMS Spam Detector")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

bundle = load_model()
st.caption(f"Model: {bundle['name']} + TF-IDF")

examples = {
    "Custom": "",
    "Spam example": "URGENT! You have WON a £1000 cash prize. Call 09061701461 now to claim!",
    "Normal example": "Hey, are we still meeting for lunch at 1pm tomorrow?",
}
choice = st.selectbox("Try an example", list(examples))
message = st.text_area("Enter an SMS message", value=examples[choice], height=120)

if st.button("Check", type="primary") and message.strip():
    proba = bundle["pipeline"].predict_proba([message])[0][1]
    if proba >= 0.5:
        st.error(f"🚫 SPAM  (confidence {proba:.1%})")
    else:
        st.success(f"✅ NOT SPAM  (spam probability {proba:.1%})")
    st.progress(float(proba))
