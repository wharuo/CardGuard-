
import numpy as np
import pandas as pd
from typing import Dict, Any

def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # Compute KS statistic between distributions of scores for class 0 and 1
    s0 = np.sort(y_score[y_true == 0])
    s1 = np.sort(y_score[y_true == 1])
    # Empirical CDFs
    grid = np.unique(np.concatenate([s0, s1]))
    cdf0 = np.searchsorted(s0, grid, side='right') / max(len(s0), 1)
    cdf1 = np.searchsorted(s1, grid, side='right') / max(len(s1), 1)
    return float(np.max(np.abs(cdf1 - cdf0)))

def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    # Population Stability Index on predicted probabilities
    expected = np.asarray(expected)
    actual = np.asarray(actual)
    # Define bins on expected distribution
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.quantile(expected, quantiles)
    cuts[0], cuts[-1] = -np.inf, np.inf
    e_counts = np.histogram(expected, bins=cuts)[0] / max(len(expected), 1)
    a_counts = np.histogram(actual, bins=cuts)[0] / max(len(actual), 1)
    # Avoid zeros
    e_counts = np.clip(e_counts, 1e-6, None)
    a_counts = np.clip(a_counts, 1e-6, None)
    return float(np.sum((a_counts - e_counts) * np.log(a_counts / e_counts)))

def drift_report(baseline_scores: np.ndarray, current_scores: np.ndarray) -> Dict[str, Any]:
    val = psi(baseline_scores, current_scores, bins=10)
    return {"psi": val, "psi_flag": "high" if val >= 0.25 else ("moderate" if val >= 0.1 else "low")}
