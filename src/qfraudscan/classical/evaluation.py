"""Fraud-classification quality metrics and classical ML baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def classification_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "fpr": fpr, "accuracy": (tp + tn) / max(len(y_true), 1)}


def ml_baselines(X: pd.DataFrame, y, seed: int = 42, test_size: float = 0.3) -> dict:
    """Standard classical classifiers. They judge fraud-*classification* quality, not search."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed)),
        "decision_tree_d3": DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced",
                                                random_state=seed, n_jobs=-1),
    }
    out = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        out[name] = classification_metrics(y_te, model.predict(X_te))
    return out
