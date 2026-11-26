# Project 3: SMS Spam Detector

Classifies SMS messages as **spam** or **ham** (not spam). Trained on the UCI SMS Spam Collection (5,572 messages).

## Pipeline
1. **Text cleaning with regex**: URLs, phone numbers, money amounts and numbers are replaced with tokens.
2. **TF-IDF** with unigrams and bigrams.
3. **Model comparison**: Multinomial Naive Bayes vs Logistic Regression. The script keeps whichever scores the higher F1 on spam.
4. **Evaluation**: classification report and confusion matrix (`confusion_matrix.png`).
5. **Streamlit app** for live predictions.

## Run
```bash
python train.py          # downloads data, trains, saves models/spam_model.joblib
streamlit run app.py
```
