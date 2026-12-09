"""Leakage-safe feature engineering; importable for joblib serialization."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Learn feature thresholds exclusively from the training fold."""
    def fit(self, X, y=None):
        self.charge_median_ = X["MonthlyCharges"].median()
        self.tenure_median_ = X["tenure"].median()
        return self

    def transform(self, X):
        df = X.copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.loc[df["tenure"].eq(0) & df["TotalCharges"].isna(), "TotalCharges"] = 0
        df["TotalCharges_log"] = np.log1p(df["TotalCharges"])
        df["HistoricalRevenue"] = df["MonthlyCharges"] * df["tenure"]
        df["TenureSegment"] = pd.cut(df["tenure"], bins=[0, 6, 24, np.inf],
                                      labels=["New", "Mid", "Loyal"], include_lowest=True).astype(object)
        average = df["TotalCharges"].div(df["tenure"].where(df["tenure"] > 0))
        df["SpendingRatio"] = df["MonthlyCharges"].div(average.where(average > 0))
        services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        df["ServiceCount"] = df[services].eq("Yes").sum(axis=1) + df["InternetService"].isin(["DSL", "Fiber optic"]).astype(int)
        df["HighCostLongTenure"] = ((df["MonthlyCharges"] > self.charge_median_) &
                                    (df["tenure"] > self.tenure_median_)).astype(int)
        df["SeniorCitizen_MonthlyCharges"] = df["SeniorCitizen"] * df["MonthlyCharges"]
        return df

