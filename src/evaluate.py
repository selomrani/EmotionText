from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_classification_metrics(
    y_true,
    y_pred,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    per_class_f1_arr = f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names))))
    per_class_f1 = {name: float(score) for name, score in zip(class_names, per_class_f1_arr)}

    report_str = classification_report(y_true, y_pred, target_names=class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    num_errors = int(np.sum(y_true != y_pred))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": per_class_f1,
        "num_errors": num_errors,
        "total_samples": int(len(y_true)),
        "confusion_matrix": cm,
        "classification_report": report_str,
    }


def predict_keras_classes(model, X) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted class indices and probability distributions for a Keras model."""
    probs = model.predict(X, verbose=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def get_top_confused_pairs(
    y_true,
    y_pred,
    class_names: list[str],
    top_k: int = 5,
) -> pd.DataFrame:
    """Return the most frequent (actual -> predicted) misclassification pairs."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    pairs = []
    for i, actual in enumerate(class_names):
        for j, predicted in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "actual": actual,
                        "predicted": predicted,
                        "count": int(cm[i, j]),
                    }
                )
    df = pd.DataFrame(pairs)
    if df.empty:
        return df
    return df.sort_values("count", ascending=False).head(top_k).reset_index(drop=True)


def build_comparison_table(model_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build a summary comparison DataFrame across multiple evaluated models."""
    rows = []
    for name, info in model_results.items():
        metrics = info["metrics"]
        rows.append(
            {
                "Model": name,
                "Test Accuracy": round(metrics["accuracy"], 4),
                "Test Macro F1": round(metrics["macro_f1"], 4),
                "Test Weighted F1": round(metrics["weighted_f1"], 4),
                "Errors / Total": f"{metrics['num_errors']} / {metrics['total_samples']}",
                "Training Time (s)": round(info["training_time_sec"], 2)
                if info.get("training_time_sec") is not None
                else None,
                "Params": info.get("params"),
            }
        )
    return pd.DataFrame(rows)
