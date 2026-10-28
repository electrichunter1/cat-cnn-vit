"""Probability-based metrics shared by training and final evaluation."""

import numpy as np


def binary_roc_auc(targets, cat_scores):
    """Chance a randomly chosen cat ranks above a non-cat (ties count as half).

    AUC uses the scores across all possible decision thresholds. Unlike accuracy
    or F1, it does not depend on choosing one cutoff such as 0.5. Return None if
    only one class is present, because an AUC comparison then cannot be made.
    """
    targets = np.asarray(targets)
    scores = np.asarray(cat_scores, dtype=np.float64)
    if targets.ndim != 1 or scores.ndim != 1 or targets.shape != scores.shape:
        raise ValueError("targets and cat_scores must be matching one-dimensional arrays")
    if not np.isin(targets, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Expected binary labels and finite scores")
    positives = int((targets == 1).sum())
    negatives = int((targets == 0).sum())
    if not positives or not negatives:
        return None

    # Sort low to high, grouping equal scores so ties get exactly half credit.
    # Each positive outranks every negative in an earlier (lower-scored) group.
    order = np.argsort(scores, kind="stable")
    sorted_scores, sorted_targets = scores[order], targets[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    sizes = np.diff(np.r_[starts, len(scores)])
    positive_counts = np.add.reduceat(sorted_targets, starts)
    negative_counts = sizes - positive_counts
    negatives_below = np.cumsum(negative_counts) - negative_counts
    wins = np.sum(positive_counts * (negatives_below + 0.5 * negative_counts))
    return float(wins / (positives * negatives))
