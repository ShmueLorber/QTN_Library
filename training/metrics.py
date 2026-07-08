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
