
from typing import Dict, Any
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve, confusion_matrix, classification_report

def pick_threshold(y_true, y_prob, strategy='max_f1'):
    if strategy == 'fixed@0.5':
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    thresholds = np.r_[0, thresholds]
    if strategy == 'youden':
        # Youden's J via ROC is not directly available; approximate using PR maximizing (recall + precision - 1)
        scores = recall + precision - 1
        idx = np.argmax(scores)
        return float(thresholds[idx])
    # default: max_f1
    f1s = (2 * precision * recall) / (precision + recall + 1e-12)
    idx = np.nanargmax(f1s)
    return float(thresholds[idx])

def compute_metrics(y_true, y_prob, threshold=0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "threshold": float(threshold),
        "confusion_matrix": cm,
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }
