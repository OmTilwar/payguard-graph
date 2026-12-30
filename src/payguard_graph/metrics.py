"""Fraud evaluation metrics (PR-AUC, ROC-AUC, Recall@FPR, ECE) & fairness audit."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact step-wise Average Precision (PR-AUC) without external deps."""
    y = y_true.astype(np.int64)
    if y.sum() == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1)
    precision = tp / ranks
    return float((precision * y_sorted).sum() / y.sum())


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC via Mann-Whitney U rank statistic."""
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y == 1].sum()
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> tuple[float, float]:
    """Return ``(recall, threshold)`` at the largest threshold keeping FPR <= target_fpr."""
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.5
    thresholds = np.unique(y_score)[::-1]
    best_recall = 0.0
    best_thresh = float(thresholds[0] + 1e-6)
    for th in thresholds:
        pred = y_score >= th
        fp = int((pred & (y == 0)).sum())
        fpr = fp / n_neg
        if fpr <= target_fpr:
            tp = int((pred & (y == 1)).sum())
            rec = tp / n_pos
            if rec >= best_recall:
                best_recall = rec
                best_thresh = float(th)
        else:
            break
    return float(best_recall), float(best_thresh)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    r1, th1 = recall_at_fpr(y_true, y_prob, 0.01)
    r5, th5 = recall_at_fpr(y_true, y_prob, 0.05)
    return {
        "pr_auc": round(pr_auc(y_true, y_prob), 4),
        "roc_auc": round(roc_auc(y_true, y_prob), 4),
        "recall_at_1pct_fpr": round(r1, 4),
        "threshold_at_1pct_fpr": round(th1, 4),
        "recall_at_5pct_fpr": round(r5, 4),
        "threshold_at_5pct_fpr": round(th5, 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "brier": round(float(np.mean((y_prob - y_true) ** 2)), 4),
    }


def _group_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pos = y_true == 1
    neg = y_true == 0
    tp = int((y_pred & pos).sum())
    fp = int((y_pred & neg).sum())
    tpr = tp / int(pos.sum()) if pos.any() else 0.0
    fpr = fp / int(neg.sum()) if neg.any() else 0.0
    return {
        "count": int(len(y_true)),
        "positives": int(pos.sum()),
        "tpr": round(float(tpr), 4),
        "fpr": round(float(fpr), 4),
    }


def fairness_audit_and_calibrate(
    y_val: np.ndarray,
    val_prob: np.ndarray,
    val_groups: Sequence[str],
    y_test: np.ndarray,
    test_prob: np.ndarray,
    test_groups: Sequence[str],
    target_fpr: float = 0.03,
) -> dict[str, object]:
    """Compare global threshold vs. per-group FPR-calibrated thresholds (Equalized Odds audit)."""
    vg = np.asarray(val_groups)
    tg = np.asarray(test_groups)
    unique_groups = sorted(set(vg.tolist()) | set(tg.tolist()))

    # 1. Single global threshold fit on validation set for target_fpr
    _, global_th = recall_at_fpr(y_val, val_prob, target_fpr)
    global_pred = test_prob >= global_th

    before: dict[str, dict[str, float]] = {}
    for grp in unique_groups:
        mask = tg == grp
        if mask.any():
            before[grp] = _group_rates(y_test[mask], global_pred[mask])

    # 2. Per-group threshold calibrated on validation set to cap each tier's FPR
    group_thresholds: dict[str, float] = {}
    after_pred = np.zeros_like(global_pred, dtype=bool)
    for grp in unique_groups:
        vm = vg == grp
        tm = tg == grp
        if vm.any() and (y_val[vm] == 0).any():
            neg_scores = np.sort(val_prob[vm][y_val[vm] == 0])
            idx = min(len(neg_scores) - 1, int(np.ceil((1.0 - target_fpr) * len(neg_scores))) - 1)
            th = float(neg_scores[max(0, idx)] + 1e-6)
        else:
            th = global_th
        group_thresholds[grp] = round(th, 4)
        if tm.any():
            after_pred[tm] = test_prob[tm] >= th

    after: dict[str, dict[str, float]] = {}
    for grp in unique_groups:
        mask = tg == grp
        if mask.any():
            after[grp] = _group_rates(y_test[mask], after_pred[mask])

    fprs_before = [d["fpr"] for d in before.values()]
    fprs_after = [d["fpr"] for d in after.values()]
    tprs_before = [d["tpr"] for d in before.values() if d["positives"] > 0]
    tprs_after = [d["tpr"] for d in after.values() if d["positives"] > 0]

    return {
        "target_fpr": target_fpr,
        "global_threshold": round(global_th, 4),
        "group_thresholds": group_thresholds,
        "before_global_threshold": before,
        "after_group_calibration": after,
        "fpr_gap_before": round(max(fprs_before) - min(fprs_before), 4) if fprs_before else 0.0,
        "fpr_gap_after": round(max(fprs_after) - min(fprs_after), 4) if fprs_after else 0.0,
        "tpr_gap_before": round(max(tprs_before) - min(tprs_before), 4) if tprs_before else 0.0,
        "tpr_gap_after": round(max(tprs_after) - min(tprs_after), 4) if tprs_after else 0.0,
    }
