"""Holdout classification metrics; Average Precision is the selection metric."""
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             accuracy_score, precision_recall_curve, auc,
                             average_precision_score)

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

