import joblib
import pandas as pd

MODEL_PATH = "models/best_churn_model.pkl"


def predict_churn(input_data):
    model = joblib.load(MODEL_PATH)

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if probability < 0.35:
        risk = "Low Risk"
    elif probability < 0.65:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    return prediction, probability, risk