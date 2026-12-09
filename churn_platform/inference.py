"""Batch and one-customer prediction against a fitted raw-input pipeline."""
import joblib
import pandas as pd

def predict_churn(customer_data, model=None, model_path="best_churn_model.pkl"):
    if model is None:
        model = joblib.load(model_path)
    frame = customer_data.copy() if isinstance(customer_data, pd.DataFrame) else pd.DataFrame([customer_data])
    probabilities = model.predict_proba(frame)[:, 1]
    return pd.DataFrame({"churn_prediction": model.predict(frame),
                         "churn_probability": probabilities}, index=frame.index)

