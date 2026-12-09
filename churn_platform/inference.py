"""Batch and one-customer prediction against a fitted raw-input pipeline."""
import joblib
import numpy as np
import pandas as pd


def predict_churn(customer_data, model=None, model_path="best_churn_model.pkl",
                  threshold=0.5):
    """Score from raw records; externally chosen threshold must not use test labels."""
    if not (0 < threshold <= 1):
        raise ValueError("threshold must be in (0, 1]")
    if model is None:
        from churn_platform.release import verify_release
        verify_release(model_path=model_path)
        model = joblib.load(model_path)
    frame = customer_data.copy() if isinstance(customer_data, pd.DataFrame) else pd.DataFrame([customer_data])
    probabilities = model.predict_proba(frame)[:, 1]
    return pd.DataFrame({
        "churn_prediction": (probabilities >= threshold).astype(int),
        "churn_probability": probabilities,
    }, index=frame.index)
