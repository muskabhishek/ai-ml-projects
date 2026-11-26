"""
Gradio web app for the sentiment analyzer.
Run:  python app.py   -> opens http://127.0.0.1:7860
"""

import gradio as gr
import pandas as pd

from sentiment import analyze, summarize


def single(text: str):
    if not text.strip():
        return {}
    row = analyze([text]).iloc[0]
    return {"positive": row["positive"], "neutral": row["neutral"], "negative": row["negative"]}


def batch(file):
    if file is None:
        return None, "Upload a CSV with a 'review' column."
    df = pd.read_csv(file.name if hasattr(file, "name") else file)
    if "review" not in df.columns:
        return None, "CSV must have a 'review' column."
    result = analyze(df["review"].astype(str).tolist())
    s = summarize(result)
    dist = ", ".join(f"{k}: {v:.0%}" for k, v in s["distribution"].items())
    return result[["review", "sentiment", "confidence"]], f"**{s['total']} reviews** | {dist} | Net score: **{s['net_score']}**"


with gr.Blocks(title="Review Sentiment Analyzer") as demo:
    gr.Markdown("# 💬 Review Sentiment Analyzer\nPowered by a RoBERTa transformer from Hugging Face.")
    with gr.Tab("Single review"):
        inp = gr.Textbox(label="Review", lines=3, placeholder="Type a product review...")
        out = gr.Label(label="Sentiment", num_top_classes=3)
        gr.Button("Analyze", variant="primary").click(single, inp, out)
        gr.Examples(
            ["The battery life is incredible!", "It broke after two days.", "The box was blue."],
            inputs=inp,
        )
    with gr.Tab("Batch (CSV)"):
        f = gr.File(label="CSV with a 'review' column", file_types=[".csv"])
        summary = gr.Markdown()
        table = gr.Dataframe()
        gr.Button("Analyze file", variant="primary").click(batch, f, [table, summary])

if __name__ == "__main__":
    demo.launch()
