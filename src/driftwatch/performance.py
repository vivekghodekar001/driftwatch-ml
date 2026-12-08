"""Delayed-label performance metrics (classification + regression)."""

from __future__ import annotations

import math

import numpy as np


def _auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([neg, pos]))
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    all_scores = np.concatenate([neg, pos])
    for v in np.unique(all_scores):
        mask = all_scores == v
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    rank_pos = ranks[len(neg) :].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def classification_performance(labels: list, predictions: list, scores: list | None = None) -> dict:
    pairs = [(lab, p) for lab, p in zip(labels, predictions) if lab is not None and p is not None]
    if not pairs:
        return {"available": False, "reason": "no labelled rows"}
    classes = sorted({str(lab) for lab, _ in pairs})
    pos = classes[-1]
    y = np.array([1 if str(lab) == pos else 0 for lab, _ in pairs])
    pred = np.array([1 if str(p) == pos else 0 for _, p in pairs])
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        "available": True,
        "problem_type": "classification",
        "n": len(pairs),
        "positive_class": pos,
        "accuracy": round(float((y == pred).mean()), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "positive_prediction_rate": round(float(pred.mean()), 4),
        "positive_label_rate": round(float(y.mean()), 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
    if scores:
        s = [x for x, (lab, p) in zip(scores, pairs) if isinstance(x, (int, float))]
        if len(s) == len(pairs):
            auc = _auc(y, np.array(s, dtype=float))
            out["roc_auc"] = round(auc, 4) if auc is not None else None
    return out


def regression_performance(labels: list, predictions: list) -> dict:
    pairs = [
        (float(lab), float(p))
        for lab, p in zip(labels, predictions)
        if isinstance(lab, (int, float))
        and isinstance(p, (int, float))
        and not math.isnan(float(lab))
        and not math.isnan(float(p))
    ]
    if not pairs:
        return {"available": False, "reason": "no labelled rows"}
    y = np.array([lab for lab, _ in pairs])
    pred = np.array([p for _, p in pairs])
    err = pred - y
    ss_res = float((err**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    mape_mask = y != 0
    return {
        "available": True,
        "problem_type": "regression",
        "n": len(pairs),
        "mae": round(float(np.abs(err).mean()), 4),
        "rmse": round(float(math.sqrt((err**2).mean())), 4),
        "mape": round(float(np.abs(err[mape_mask] / y[mape_mask]).mean()), 4) if mape_mask.any() else None,
        "r2": round(1 - ss_res / ss_tot, 4) if ss_tot else None,
        "bias": round(float(err.mean()), 4),
    }


def performance_drop(current: dict, baseline: dict | None) -> float:
    """Normalized 0-1 performance degradation vs baseline (0 = no drop)."""
    if not current.get("available") or not baseline or not baseline.get("available"):
        return 0.0
    if current["problem_type"] == "classification":
        base, cur = baseline.get("f1"), current.get("f1")
        if base:
            return float(min(1.0, max(0.0, (base - cur) / base / 0.2)))  # 20% F1 drop = max
    else:
        base, cur = baseline.get("rmse"), current.get("rmse")
        if base:
            return float(min(1.0, max(0.0, (cur - base) / base / 0.5)))  # 50% RMSE rise = max
    return 0.0
