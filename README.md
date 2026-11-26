# AI / ML Python Projects

Ten Python projects covering regex, REST APIs, classical machine learning, time-series forecasting, recommender systems, transformers, and an AI agent that uses tools on its own.

| # | Project | Key tech | Result |
|---|---------|----------|--------|
| 1 | [Regex Text Validator & Extractor](project01_regex_text_validator) | `re` (groups, lookarounds, `sub`), argparse, pytest | Extracts 7 data types, masks PII, 6 tests pass |
| 2 | [Expense Tracker REST API](project02_expense_tracker_api) | FastAPI, Pydantic, SQLAlchemy, SQLite | Full CRUD + filters + reports, 4 tests pass |
| 3 | [SMS Spam Detector](project03_spam_detector) | TF-IDF, Naive Bayes, Streamlit | 99% accuracy, spam F1 = 0.965 |
| 4 | [House Price Prediction](project04_house_price_prediction) | scikit-learn, Gradient Boosting, EDA | R² = 0.837, MAE ≈ $30k |
| 5 | [Customer Churn Prediction](project05_customer_churn) | XGBoost, SHAP, pipelines | ROC-AUC = 0.84, churn recall 75% |
| 6 | [Sales Forecasting Dashboard](project06_sales_forecasting) | Prophet, Plotly, Streamlit | 90-day forecast error (MAPE) ≈ 6% |
| 7 | [Movie Recommender](project07_movie_recommender) | TF-IDF, cosine similarity, MovieLens | Content-based + weighted rating |
| 8 | [Review Sentiment Analyzer](project08_sentiment_analyzer) | Hugging Face Transformers (RoBERTa), Gradio | 3-class sentiment + net score |
| 9 | [AI Research Agent](project09_ai_research_agent) | LangGraph, Ollama (local LLM), tool calling | Agent that searches, calculates and writes reports |
| 10 | [Credit Card Fraud Detection](project10_fraud_detection) | SMOTE, XGBoost, Isolation Forest, FastAPI, Docker | PR-AUC = 0.64 on 1% fraud, REST API |

## Setup (Windows)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # project 8
```
For project 9, install [Ollama](https://ollama.com/download) and run `ollama pull qwen2.5:1.5b`.

Each project folder has its own README with run commands.
