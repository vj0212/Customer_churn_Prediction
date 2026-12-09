"""Source loading with one shared, strict schema across training and SQL mart."""
import pandas as pd
from churn_platform.contracts import validate_customer_source


def load_data(path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    validate_customer_source(df)
    for col in df.select_dtypes(include="object").columns:
        if df[col].nunique() < 10:
            df[col] = df[col].astype("category")
    return df
