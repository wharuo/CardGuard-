
from cardguard.metrics import pick_threshold, compute_metrics
import numpy as np

def test_pick_threshold():
    y_true = np.array([0,0,0,1,1,1])
    y_prob = np.array([0.1,0.2,0.3,0.6,0.7,0.9])
    thr = pick_threshold(y_true, y_prob, strategy='max_f1')
    assert 0 <= thr <= 1

def test_compute_metrics():
    y_true = np.array([0,0,1,1])
    y_prob = np.array([0.1,0.2,0.8,0.9])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert 'roc_auc' in m and 'pr_auc' in m
