"""Source data loading and target mapping."""
import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    for col in df.select_dtypes(include='object').columns:
        if df[col].nunique() < 10:
            df[col] = df[col].astype('category')
    return df

