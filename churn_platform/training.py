"""Training entrypoint: python -m churn_platform.training."""
import argparse
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from churn_platform.data import load_data
from churn_platform.eda import perform_eda, cluster_customers
from churn_platform.modeling import build_preprocessor, train_models
from churn_platform.evaluation import evaluate_model
from churn_platform.inference import predict_churn

def main():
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
    preprocessor = build_preprocessor()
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
    main()
