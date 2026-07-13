"""
training.metrics — classification evaluation metrics.

Pure label-comparison metrics (no physics): consumes integer class-index arrays.
Port of the QAutoencoder MATLAB recognitionRates.m recognition-rate calculation
(macro-averaged per-class precision/recall, global accuracy), without its
unique()-based class-index fragility -- classes here are always the fixed
range 0..n_classes-1.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy:            float
    precision:           float       # macro-averaged over classes
    recall:              float       # macro-averaged over classes
    precision_per_class: np.ndarray
    recall_per_class:    np.ndarray


def accuracy_precision_recall(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int,
) -> ClassificationMetrics:
    """
    accuracy  = (# correct) / (# samples)
    recall_c  = TP_c / (# actual positives of class c)
    precision_c = TP_c / (# predicted positives of class c)   (NaN if class c is never predicted)
    precision/recall are the mean of the per-class values, ignoring NaNs.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    precision_per_class = np.full(n_classes, np.nan)
    recall_per_class    = np.full(n_classes, np.nan)
    for c in range(n_classes):
        actual_pos    = np.sum(y_true == c)
        predicted_pos = np.sum(y_pred == c)
        true_pos      = np.sum((y_true == c) & (y_pred == c))
        if predicted_pos > 0:
            precision_per_class[c] = true_pos / predicted_pos
        if actual_pos > 0:
            recall_per_class[c] = true_pos / actual_pos

    accuracy = float(np.mean(y_true == y_pred))
    return ClassificationMetrics(
        accuracy            = accuracy,
        precision           = float(np.nanmean(precision_per_class)),
        recall              = float(np.nanmean(recall_per_class)),
        precision_per_class = precision_per_class,
        recall_per_class    = recall_per_class,
    )


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """n_classes x n_classes count matrix, rows = true label, columns = predicted label."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t in range(n_classes):
        for p in range(n_classes):
            cm[t, p] = np.sum((y_true == t) & (y_pred == p))
    return cm


# ---------------------------------------------------------------------------
# Clustering evaluation metrics (reporting only -- never consulted by a
# clustering cost function, see models/clustering.py's module docstring).
# Port of Qlustering_matlab_files/randomIndex.m and evaluateClusteringPerformance.m.
# ---------------------------------------------------------------------------

def _comb2(x):
    """n choose 2, elementwise; x may be a scalar or an ndarray of counts."""
    x = np.asarray(x, dtype=float)
    return x * (x - 1) / 2.0


def _contingency_table(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_classes = np.unique(y_true)
    pred_classes = np.unique(y_pred)
    table = np.zeros((len(true_classes), len(pred_classes)), dtype=int)
    for i, t in enumerate(true_classes):
        for j, p in enumerate(pred_classes):
            table[i, j] = np.sum((y_true == t) & (y_pred == p))
    return table


def rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Fraction of sample pairs on which y_true and y_pred agree (both
    same-cluster or both different-cluster). Permutation-invariant to
    cluster/label relabeling.
    """
    n = len(np.asarray(y_true))
    total_pairs = _comb2(n)
    if total_pairs == 0:
        return 1.0

    table          = _contingency_table(y_true, y_pred)
    sum_comb_table = np.sum(_comb2(table))
    sum_comb_rows  = np.sum(_comb2(table.sum(axis=1)))
    sum_comb_cols  = np.sum(_comb2(table.sum(axis=0)))

    agree_same = sum_comb_table
    agree_diff = total_pairs - sum_comb_rows - sum_comb_cols + sum_comb_table
    return float((agree_same + agree_diff) / total_pairs)


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Rand Index corrected for chance agreement (can be negative; 1.0 = perfect)."""
    n = len(np.asarray(y_true))
    total_pairs = _comb2(n)
    if total_pairs == 0:
        return 1.0

    table          = _contingency_table(y_true, y_pred)
    sum_comb_table = np.sum(_comb2(table))
    sum_comb_rows  = np.sum(_comb2(table.sum(axis=1)))
    sum_comb_cols  = np.sum(_comb2(table.sum(axis=0)))

    expected_index = sum_comb_rows * sum_comb_cols / total_pairs
    max_index      = 0.5 * (sum_comb_rows + sum_comb_cols)
    denom          = max_index - expected_index
    if denom == 0:
        return 1.0
    return float((sum_comb_table - expected_index) / denom)


def cluster_purity(y_true: np.ndarray, y_pred: np.ndarray, n_clusters: int) -> float:
    """
    For each predicted cluster, count samples matching that cluster's most
    common true label; sum over clusters, normalize by sample count.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    correct = 0
    for c in range(n_clusters):
        mask = y_pred == c
        if not np.any(mask):
            continue
        counts = np.bincount(y_true[mask])
        correct += counts.max()
    return float(correct / len(y_true))


def best_cluster_label_mapping(y_true: np.ndarray, y_pred: np.ndarray, n_clusters: int) -> np.ndarray:
    """
    Hungarian-matched mapping from predicted cluster index -> best-aligned true
    label, for display purposes only (e.g. before plotting a confusion matrix).
    Never used by rand_index/adjusted_rand_index/cluster_purity, which are
    permutation-invariant by construction.
    """
    from scipy.optimize import linear_sum_assignment

    cm = confusion_matrix(y_true, y_pred, n_clusters)  # rows=true, cols=predicted cluster
    row_ind, col_ind = linear_sum_assignment(-cm)       # maximize matched counts
    mapping = np.arange(n_clusters)
    mapping[col_ind] = row_ind
    return mapping
