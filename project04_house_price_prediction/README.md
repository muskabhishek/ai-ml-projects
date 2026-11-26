# Project 4: House Price Prediction

A regression model that predicts median house prices for California districts (20,640 records, scikit-learn dataset).

## Workflow
1. **EDA**: correlation heatmap, price distribution, prices on a map (`plots/`).
2. **Feature engineering**: `RoomsPerPerson`, `BedroomRatio`.
3. **Model comparison** with 5-fold cross-validation: Linear Regression, Random Forest, Gradient Boosting.
4. **Evaluation** on held-out test data: R², MAE, RMSE, and an actual-vs-predicted plot.
5. **Feature importance**, plus an interactive `predict.py`.

## Run
```bash
python train.py      # trains the models and saves plots and the best model
python predict.py    # asks for house details and predicts a price
```
