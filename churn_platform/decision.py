"""Validation-only retention decisions; never tune a cutoff on test labels."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    precision_score, recall_score, f1_score, brier_score_loss,
    log_loss, roc_auc_score, average_precision_score,
)
from sklearn.model_selection import StratifiedKFold


def cross_validated_probabilities(estimator, X, y, n_splits=5, seed=42):
    """Out-of-fold predictions using a *fixed* model specification.

    Hyperparameters were selected using the same development data. These OOF
    scores are suitable for exploratory threshold selection, not unbiased
    estimates of a fully nested model-selection procedure.
    """
    y_array = np.asarray(y)
    scores = np.empty(len(y_array), dtype=float)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for training_indices, validation_indices in cv.split(X, y_array):
        fold_model = clone(estimator)
        fold_model.fit(X.iloc[training_indices], y_array[training_indices])
        scores[validation_indices] = fold_model.predict_proba(X.iloc[validation_indices])[:, 1]
    return scores


def choose_threshold(y, probabilities, beta=2.0):
    """Select the F-beta-maximizing cutoff on *development* predictions only.

    A lower threshold increases sensitivity to churn. Stable ties favour the
    higher threshold, so fewer customers receive intervention.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    y_array = np.asarray(y).astype(int)
    p = np.asarray(probabilities, dtype=float)
    if len(y_array) != len(p) or not len(y_array):
        raise ValueError("y and probabilities must have equal, non-zero lengths")
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite values in [0, 1]")
    cutoffs = np.unique(np.r_[p, 1.0])
    beta_sq = beta * beta
    best_threshold, best_score = 1.0, -1.0
    for threshold in cutoffs:
        predicted = p >= threshold
        tp = int(np.count_nonzero(predicted & (y_array == 1)))
        fp = int(np.count_nonzero(predicted & (y_array == 0)))
        fn = int(np.count_nonzero(~predicted & (y_array == 1)))
        denominator = (1 + beta_sq) * tp + beta_sq * fn + fp
        score = (1 + beta_sq) * tp / denominator if denominator else 0.0
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and threshold > best_threshold
        ):
            best_score, best_threshold = score, threshold
    return {"threshold": float(best_threshold), "development_f2": float(best_score)}


def top_k_metrics(y, probabilities, fractions=(0.05, 0.10, 0.20, 0.30)):
    """Deterministic top-of-list diagnostics, not treatment effect estimates."""
    y_array = np.asarray(y).astype(int)
    p = np.asarray(probabilities, dtype=float)
    if len(p) != len(y_array) or len(p) == 0:
        raise ValueError("y and probabilities must be nonempty and aligned")
    ordering = np.argsort(-p, kind="stable")
    positive_count = int(y_array.sum())
    prevalence = positive_count / len(y_array)
    results = {}
    for fraction in fractions:
        if not (0 < fraction <= 1):
            raise ValueError("fractions must be in (0, 1]")
        n = max(1, int(np.ceil(len(p) * fraction)))
        selected_positives = int(y_array[ordering[:n]].sum())
        precision = selected_positives / n
        results[str(int(round(fraction * 100)))] = {
            "targeted_customers": n,
            "observed_churners": selected_positives,
            "precision_at_k": precision,
            "recall_at_k": selected_positives / positive_count if positive_count else 0.0,
            "lift_at_k": precision / prevalence if prevalence else 0.0,
        }
    return results


def decision_metrics(y, probabilities, threshold):
    y_array = np.asarray(y).astype(int)
    p = np.asarray(probabilities, dtype=float)
    predicted = (p >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "targeted_customers": int(predicted.sum()),
        "precision": float(precision_score(y_array, predicted, zero_division=0)),
        "recall": float(recall_score(y_array, predicted, zero_division=0)),
        "f2": float(f1_score(y_array, predicted, beta=2, zero_division=0))
        if False else float(_fbeta(y_array, predicted, beta=2.0)),
    }


def _fbeta(y, predictions, beta):
    tp = int(np.count_nonzero((y == 1) & (predictions == 1)))
    fp = int(np.count_nonzero((y == 0) & (predictions == 1)))
    fn = int(np.count_nonzero((y == 1) & (predictions == 0)))
    b2 = beta * beta
    denominator = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / denominator if denominator else 0.0


def probability_diagnostics(y, probabilities):
    """Probability quality; model scores are not calibrated by this function."""
    y_array = np.asarray(y).astype(int)
    p = np.asarray(probabilities, dtype=float)
    return {
        "brier_score": float(brier_score_loss(y_array, p)),
        "log_loss": float(log_loss(y_array, p, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y_array, p)),
        "average_precision": float(average_precision_score(y_array, p)),
    }
