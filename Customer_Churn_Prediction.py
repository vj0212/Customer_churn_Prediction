import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy import stats
import joblib
import warnings
from itertools import combinations

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, accuracy_score, precision_recall_curve, auc
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# 1. Load and Clean Data
def load_data(path):
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    for col in df.select_dtypes(include='object').columns:
        if df[col].nunique() < 10:
            df[col] = df[col].astype('category')
    return df

# 2. Exploratory Data Analysis (EDA)
def perform_eda(df):
    print("\n\n-*-*-* EDA: Data Overview -*-*-*-\n")
    print("Shape:", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nTarget Distribution:\n", df['Churn'].value_counts(normalize=True))

    df['TotalCharges_log'] = np.log1p(df['TotalCharges'])
    df['HistoricalRevenue'] = df['MonthlyCharges'] * df['tenure']

    # Violin Plots
    plt.figure(figsize=(12, 4))
    for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges'], 1):
        plt.subplot(1, 3, i)
        sns.violinplot(data=df, x='Churn', y=col)
        plt.title(f'Violin Plot - {col} by Churn')
    plt.tight_layout()
    plt.show()

    # Correlation Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[['tenure', 'MonthlyCharges', 'TotalCharges', 'HistoricalRevenue']].corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Matrix')
    plt.show()

    # Dynamic Bubble Dashboard
    fig = px.scatter(
        df,
        x='tenure',
        y='MonthlyCharges',
        color='Churn',
        size='HistoricalRevenue',
        hover_data=['Contract', 'PaymentMethod', 'InternetService'],
        title='Churn Pattern by Tenure & Monthly Charges (Bubble Size = HistoricalRevenue)',
        color_discrete_map={0: 'blue', 1: 'red'}
    )
    fig.show()

    plt.figure(figsize=(12, 4))
    for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges_log'], 1):
        plt.subplot(1, 3, i)
        sns.kdeplot(data=df, x=col, hue='Churn', fill=True)
        plt.title(f"{col} Distribution by Churn")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    for i, col in enumerate(['tenure', 'MonthlyCharges', 'TotalCharges'], 1):
        plt.subplot(1, 3, i)
        sns.boxplot(data=df, x='Churn', y=col)
        plt.title(f"{col} vs Churn")
    plt.tight_layout()
    plt.show()

    print("\n\n-*-*-*  HistoricalRevenue Analysis *-*-*-\n")
    clv_mean = df.groupby('Churn')['HistoricalRevenue'].mean()
    gain = ((clv_mean[0] - clv_mean[1]) / clv_mean[1]) * 100
    print(f"Churn=0 HistoricalRevenue: ${clv_mean[0]:,.2f}, Churn=1 HistoricalRevenue: ${clv_mean[1]:,.2f}")
    print(f"\n Non-churned customers are worth ~{gain:.1f}% more than churned ones.\n")

    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x='Churn', y='HistoricalRevenue')
    plt.title('HistoricalRevenue Distribution by Churn')
    plt.show()

# 3. Feature Engineering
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

# 4. Clustering for Segmentation
def cluster_customers(df):
    X_cluster = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'HistoricalRevenue']]
    X_scaled = StandardScaler().fit_transform(X_cluster)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['Cluster'], palette='tab10')
    plt.title("Customer Segments via K-Means (PCA-reduced)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.show()

    print("\nCluster Summary:\n")
    print(df.groupby('Cluster')[['Churn', 'HistoricalRevenue', 'MonthlyCharges', 'tenure']].mean())
    return df

# 5. Model Training and Comparison
def train_models(X_train, y_train, preprocessor):
    candidates = {
        "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=42),
                               {"classifier__C": [0.1, 1, 10], "classifier__class_weight": [None, "balanced"]}),
        "RandomForest": (RandomForestClassifier(random_state=42, n_jobs=1),
                         {"classifier__max_depth": [5, 10, None], "classifier__class_weight": [None, "balanced"]}),
        "XGBoost": (XGBClassifier(eval_metric="aucpr", random_state=42, n_jobs=1),
                    {"classifier__max_depth": [3, 5], "classifier__learning_rate": [0.05, 0.1]})
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    searches = {}
    for name, (clf, grid) in candidates.items():
        pipe = Pipeline([("features", ChurnFeatures()), ("preprocessing", preprocessor),
                         ("classifier", clf)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="average_precision", n_jobs=-1,
                              error_score="raise")
        search.fit(X_train, y_train)
        searches[name] = search
    return searches

# 6. Evaluation and raw-record inference
def evaluate_model(model, X, y):
    p = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    precision, recall, _ = precision_recall_curve(y, p)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "average_precision": average_precision_score(y, p),
        "pr_auc_trapezoidal": auc(recall, precision),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()
    }


def predict_churn(customer_data, model=None, model_path="best_churn_model.pkl"):
    if model is None:
        model = joblib.load(model_path)
    frame = customer_data.copy() if isinstance(customer_data, pd.DataFrame) else pd.DataFrame([customer_data])
    probabilities = model.predict_proba(frame)[:, 1]
    return pd.DataFrame({"churn_prediction": model.predict(frame),
                         "churn_probability": probabilities}, index=frame.index)


def main():
    import argparse
    import json
    from sklearn.dummy import DummyClassifier
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="WA_Fn-UseC_-Telco-Customer-Churn.csv")
    parser.add_argument("--eda", action="store_true")
    args = parser.parse_args()
    df = load_data(args.data)
    if df["Churn"].isna().any():
        raise ValueError("Invalid churn labels")
    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42)
    if args.eda:
        exploratory = X_train.assign(Churn=y_train).copy()
        exploratory["TotalCharges"] = exploratory["TotalCharges"].fillna(exploratory["TotalCharges"].median())
        perform_eda(exploratory)
        cluster_customers(exploratory)
    numeric = ["tenure", "MonthlyCharges", "TotalCharges_log", "HistoricalRevenue",
               "SpendingRatio", "ServiceCount", "HighCostLongTenure", "SeniorCitizen_MonthlyCharges"]
    categorical = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                   "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                   "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                   "Contract", "PaperlessBilling", "PaymentMethod", "TenureSegment"]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    searches = train_models(X_train, y_train, preprocessor)
    winner = max(searches, key=lambda name: searches[name].best_score_)
    model = searches[winner].best_estimator_
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
    report = {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "development_cv_average_precision": {name: float(search.best_score_) for name, search in searches.items()},
        "selected_model": winner,
        "selected_parameters": searches[winner].best_params_,
        "test_metrics": evaluate_model(model, X_test, y_test),
        "test_baseline": evaluate_model(dummy, X_test, y_test)
    }
    with open("evaluation_results.json", "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    joblib.dump(model, "best_churn_model.pkl")
    predictions = predict_churn(X_test, model)
    predictions.insert(0, "customerID", df.loc[X_test.index, "customerID"])
    predictions.to_csv("customer_predictions.csv", index=False)


if __name__ == "__main__":
    # Import by module name so custom transformers remain loadable by joblib.
    from Customer_Churn_Prediction import main
    main()
