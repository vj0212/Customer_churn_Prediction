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
from churn_platform.decision import (cross_validated_probabilities, choose_threshold,
                                    top_k_metrics, decision_metrics, probability_diagnostics)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="WA_Fn-UseC_-Telco-Customer-Churn.csv")
    parser.add_argument("--eda", action="store_true")
    parser.add_argument("--skip-decision-analysis", action="store_true", help="Disable optional development-only threshold analysis")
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
    if not args.skip_decision_analysis:
        # The final holdout is NEVER used to select a threshold. Out-of-fold
        # development scores use the fixed, CV-selected model specification.
        development_scores = cross_validated_probabilities(model, X_train, y_train)
        selection = choose_threshold(y_train, development_scores, beta=2)
        holdout_scores = model.predict_proba(X_test)[:, 1]
        decision_report = {
            "methodology": {
                "threshold_selection": "F2 maximized on 5-fold development out-of-fold predictions",
                "hyperparameter_selection": "same development dataset (not nested CV)",
                "holdout_used_for_selection": False,
                "calibration_method": "none (diagnostics only)",
                "score_interpretation": "observed ranking and probability quality, not intervention effect",
            },
            "development_threshold_selection": selection,
            "development_probability_diagnostics": probability_diagnostics(y_train, development_scores),
            "holdout_probability_diagnostics": probability_diagnostics(y_test, holdout_scores),
            "holdout_default_decision": decision_metrics(y_test, holdout_scores, threshold=0.5),
            "holdout_development_selected_decision": decision_metrics(
                y_test, holdout_scores, threshold=selection["threshold"]
            ),
            "holdout_top_k": top_k_metrics(y_test, holdout_scores),
        }
        with open("decision_results.json", "w") as handle:
            json.dump(decision_report, handle, indent=2)
        print(json.dumps(decision_report, indent=2))
        # Separate targeting output: preserve the Batch 1 baseline CSV untouched.
        targeted = predict_churn(X_test, model, threshold=selection["threshold"])
        targeted.insert(0, "customerID", df.loc[X_test.index, "customerID"])
        targeted.to_csv("retention_targeting.csv", index=False)

if __name__ == "__main__":
    main()
