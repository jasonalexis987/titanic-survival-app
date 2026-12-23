# Titanic Survival App

A Streamlit app that explores the Titanic passenger data and predicts whether a passenger would have survived.

**Live app:** ADD-YOUR-STREAMLIT-URL-HERE

## Run it locally

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Data, charts and prediction form |
| `train_model.py` | Trains and evaluates the model, then saves it |
| `data/train.csv` | Titanic passenger data (891 rows) |
| `models/titanic.joblib` | Trained random forest |
| `models/metrics.json` | Test accuracy and confusion matrix |

## Model

- Target: `Survived`
- Features: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
- Missing `Age` is filled with the training median, missing `Embarked` with the most common port
- Stratified 80/20 split, `RandomForestClassifier`
- Test accuracy: 81.6% on 179 passengers (always guessing "did not survive" gives 61.5%)

Data: [Kaggle, Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic)
