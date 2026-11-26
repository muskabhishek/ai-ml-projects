# Project 5: Customer Churn Prediction

Predicts which telecom customers are likely to leave, and uses **SHAP** to explain why, so the business can act before losing them.

## Data
IBM Telco Customer Churn: 7,043 customers, 19 features, about 26.5% churn (imbalanced).

## Workflow
1. Data cleaning: fix blank `TotalCharges`, encode the target.
2. A `ColumnTransformer` pipeline: `StandardScaler` for numeric columns, `OneHotEncoder` for categorical ones.
3. Model comparison by ROC-AUC: Logistic Regression baseline vs **XGBoost**.
4. Class imbalance is handled with `class_weight` / `scale_pos_weight`, plus a **tuned decision threshold**.
5. **SHAP** beeswarm plot to explain the model (`plots/shap_summary.png`).
6. `predict.py` scores customers into HIGH / MEDIUM / LOW risk.

## Run
```bash
python train.py
python predict.py
```
