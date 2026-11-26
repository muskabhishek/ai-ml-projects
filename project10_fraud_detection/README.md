# Project 10: Credit Card Fraud Detection

An end-to-end fraud detection system: imbalanced-data modelling, a REST API for real-time scoring, and a Docker container for deployment.

## Highlights
- **Imbalanced data** (~1% fraud). Models are judged on **PR-AUC, precision, recall and F1**, not accuracy.
- Three approaches compared:
  1. XGBoost baseline
  2. **SMOTE + XGBoost**, using an `imblearn` pipeline so oversampling only touches training data
  3. **Isolation Forest**, unsupervised anomaly detection with no labels needed
- Precision-recall curves (`pr_curves.png`) and `model_info.json` with the metrics.
- **FastAPI** service with Pydantic validation, single and batch scoring, and risk levels with suggested actions (BLOCK / OTP / APPROVE).
- **Dockerfile** for deployment, plus API tests with pytest.

## Data
`generate_data.py` creates 200k synthetic transactions with realistic fraud patterns: distance from home, unusual amount, night-time, online, no chip/PIN. To use real data, swap in the Kaggle "Credit Card Fraud Detection" dataset.

## Run
```bash
python generate_data.py
python train.py
uvicorn api:app --reload     # http://127.0.0.1:8000/docs
pytest -v
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```
