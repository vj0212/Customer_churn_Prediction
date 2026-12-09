"""Backwards-compatible CLI and imports. Implementation: churn_platform package."""
from churn_platform.data import load_data
from churn_platform.features import ChurnFeatures
from churn_platform.eda import perform_eda, cluster_customers
from churn_platform.modeling import build_preprocessor, train_models
from churn_platform.evaluation import evaluate_model
from churn_platform.inference import predict_churn
from churn_platform.training import main

if __name__ == "__main__":
    main()
