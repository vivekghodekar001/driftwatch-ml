"""Full monitoring-run analysis: severity, root cause, recommendations.

Severity (blueprint): 100 x (0.35 weighted feature drift + 0.25 prediction
drift + 0.25 performance drop + 0.15 data-quality issues) x confidence.
Root cause: drift x importance x data-quality penalty x segment lift.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from driftwatch.engine import analyze_feature, confidence_score, data_quality
from driftwatch.performance import (
    classification_performance,
    performance_drop,
    regression_performance,
)

BANDS = [(30, "Stable"), (60, "Watch"), (80, "Investigate"), (100, "Critical")]


def severity_band(score: float) -> str:
    for limit, label in BANDS:
        if score <= limit:
            return label
    return "Critical"


def _col(rows: list[dict], name: str) -> list:
    return [r.get(name) for r in rows]


def _segment_analysis(reference, current, feature_cols, segment_col, importances):
    if not segment_col:
        return []
    ref_segments = Counter(str(r.get(segment_col)) for r in reference)
    cur_segments = Counter(str(r.get(segment_col)) for r in current)
    out = []
    for seg, n_cur in cur_segments.most_common(12):
        ref_rows = [r for r in reference if str(r.get(segment_col)) == seg]
        cur_rows = [r for r in current if str(r.get(segment_col)) == seg]
        if len(ref_rows) < 30 or len(cur_rows) < 30:
            out.append(
                {
                    "segment": seg,
                    "sample_size": n_cur,
                    "reference_size": len(ref_rows),
                    "severity": None,
                    "note": "segment too small for reliable drift",
                }
            )
            continue
        scores, drivers = [], []
        for col in feature_cols:
            m = analyze_feature(col, _col(ref_rows, col), _col(cur_rows, col), importances.get(col))
            w = importances.get(col) or 1.0
            scores.append((m["drift_score"], w))
            drivers.append((m["drift_score"] * w, col))
        weighted = sum(s * w for s, w in scores) / max(sum(w for _, w in scores), 1e-9)
        out.append(
            {
                "segment": seg,
                "sample_size": n_cur,
                "reference_size": len(ref_rows),
                "share_reference": round(ref_segments.get(seg, 0) / max(len(reference), 1), 4),
                "share_current": round(n_cur / max(len(current), 1), 4),
                "severity": round(100 * weighted, 1),
                "main_driver": max(drivers)[1] if drivers else None,
            }
        )
    return sorted(out, key=lambda s: -(s["severity"] or 0))


def _recommendations(ctx: dict) -> list[dict]:
    recs = []
    drifted = [f for f in ctx["features"] if f["drifted"]]
    important_drifted = [
        f
        for f in drifted
        if (f["importance"] or 0) >= 0.1
        or f["importance_source"] == "provided"
        and (f["importance"] or 0) >= 0.1
    ]
    perf = ctx["performance"]
    perf_drop = ctx["performance_drop_raw"]
    dq = ctx["data_quality"]

    if dq["blocking"]:
        recs.append(
            {
                "priority": "critical",
                "type": "schema_fix",
                "message": (
                    "Schema changed: required columns are missing. Block the scoring "
                    "pipeline and fix the upstream feed before any model action."
                ),
                "evidence": [i["detail"] for i in dq["issues"] if i["check"] == "missing_columns"],
            }
        )
    missing_spikes = [i for i in dq["issues"] if i["check"] == "missing_rate_spike"]
    if missing_spikes:
        recs.append(
            {
                "priority": "high",
                "type": "data_quality_investigation",
                "message": (
                    "Missing-rate spike detected. Investigate data collection/upstream joins before "
                    "retraining — this is a pipeline symptom, not necessarily concept drift."
                ),
                "evidence": [i["detail"] for i in missing_spikes],
            }
        )
    if important_drifted and perf_drop > 0.03:
        names = ", ".join(f["feature"] for f in important_drifted[:3])
        recs.append(
            {
                "priority": "high",
                "type": "retrain_candidate",
                "message": (
                    f"{len(important_drifted)} high-importance feature(s) drifted ({names}) "
                    "and performance dropped. Retraining is recommended if this persists "
                    "for one more window; validate on recent labelled data first."
                ),
                "evidence": [f"{f['feature']} drift score {f['drift_score']}" for f in important_drifted[:3]]
                + [ctx["performance_evidence"]],
            }
        )
    elif drifted and perf.get("available") and perf_drop <= 0.03:
        recs.append(
            {
                "priority": "medium",
                "type": "watch_persistence",
                "message": (
                    "Drift detected but delayed-label performance is stable. Do not retrain yet "
                    "— monitor the next two batches; drift alone does not prove model harm."
                ),
                "evidence": [
                    f"{len(drifted)} of {len(ctx['features'])} features drifted",
                    ctx["performance_evidence"],
                ],
            }
        )
    elif drifted and not perf.get("available"):
        recs.append(
            {
                "priority": "medium",
                "type": "watch_persistence",
                "message": (
                    "Drift detected; performance unknown until delayed labels arrive. Keep "
                    "monitoring and upload labels when available before deciding on retraining."
                ),
                "evidence": [f"{len(drifted)} of {len(ctx['features'])} features drifted"],
            }
        )
    low_only = (
        drifted
        and all((f["importance"] or 0) < 0.05 for f in drifted)
        and any(f["importance_source"] == "provided" for f in ctx["features"])
    )
    if low_only:
        recs.append(
            {
                "priority": "low",
                "type": "monitor_low_urgency",
                "message": (
                    "Drift is confined to low-importance features. Monitor; "
                    "investigate upstream data, no retrain needed."
                ),
                "evidence": [f["feature"] for f in drifted[:5]],
            }
        )
    pred = ctx["prediction_drift"]
    if pred and pred["drift_score"] >= 0.4 and not drifted:
        recs.append(
            {
                "priority": "high",
                "type": "serving_check",
                "message": (
                    "Prediction drift without feature drift: check model version, "
                    "decision threshold, or serving/preprocessing changes."
                ),
                "evidence": [f"prediction drift score {pred['drift_score']}"],
            }
        )
    segments = [s for s in ctx["segments"] if s.get("severity") is not None]
    if segments and ctx["severity"] > 0:
        top = segments[0]
        others = [s["severity"] for s in segments[1:]]
        if top["severity"] >= 50 and (not others or top["severity"] > 1.8 * max(np.median(others), 1)):
            recs.append(
                {
                    "priority": "medium",
                    "type": "segment_investigation",
                    "message": (
                        f"Drift is concentrated in segment '{top['segment']}' "
                        f"(severity {top['severity']}, driver {top['main_driver']}). "
                        "Create a segment-specific investigation before global retraining."
                    ),
                    "evidence": [f"segment share {top['share_reference']:.1%} -> {top['share_current']:.1%}"],
                }
            )
    if (
        ctx["prior_severities"]
        and len(ctx["prior_severities"]) >= 2
        and all(s > 60 for s in ctx["prior_severities"][-2:])
        and ctx["severity"] > 60
    ):
        recs.append(
            {
                "priority": "high",
                "type": "retrain_candidate",
                "message": (
                    "Severity has stayed above 60 for 3 consecutive windows. Open a "
                    "retraining ticket — drift is persistent, not a one-off batch effect."
                ),
                "evidence": [f"recent severities: {ctx['prior_severities'][-2:] + [ctx['severity']]}"],
            }
        )
    if not recs:
        recs.append(
            {
                "priority": "low",
                "type": "no_action",
                "message": "No significant drift found. Continue scheduled monitoring.",
                "evidence": [f"0 of {len(ctx['features'])} features crossed drift thresholds"],
            }
        )
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    return sorted(recs, key=lambda r: order[r["priority"]])


def analyze_run(
    reference: list[dict],
    current: list[dict],
    config: dict,
    baseline_performance: dict | None = None,
    prior_severities: list[float] | None = None,
) -> dict:
    """config: feature_columns, importances, prediction_column, label_column,
    segment_column, problem_type."""
    feature_cols = config["feature_columns"]
    importances = config.get("importances") or {}
    dq = data_quality(reference, current, feature_cols)
    features = []
    for col in feature_cols:
        if col in dq["missing_columns"]:
            continue
        features.append(analyze_feature(col, _col(reference, col), _col(current, col), importances.get(col)))
    weights = np.array([importances.get(f["feature"]) or 1.0 for f in features], dtype=float)
    scores = np.array([f["drift_score"] for f in features], dtype=float)
    weighted_drift = float((scores * weights).sum() / weights.sum()) if len(features) else 0.0
    drifted_weight = (
        float(weights[[f["drifted"] for f in features]].sum() / weights.sum()) if len(features) else 0.0
    )

    prediction_drift = None
    pred_col = config.get("prediction_column")
    if (
        pred_col
        and pred_col in (reference[0] if reference else {})
        and pred_col in (current[0] if current else {})
    ):
        prediction_drift = analyze_feature(pred_col, _col(reference, pred_col), _col(current, pred_col))
        prediction_drift["role"] = "prediction"

    label_col = config.get("label_column")
    performance: dict = {"available": False, "reason": "no label column configured"}
    if label_col and pred_col:
        labels = _col(current, label_col)
        preds = _col(current, pred_col)
        if any(v is not None for v in labels):
            if config.get("problem_type") == "regression":
                performance = regression_performance(
                    [v if isinstance(v, (int, float)) else None for v in labels],
                    [v if isinstance(v, (int, float)) else None for v in preds],
                )
            else:
                score_col = config.get("score_column")
                scores_list = _col(current, score_col) if score_col else None
                performance = classification_performance(labels, preds, scores_list)
        else:
            performance = {"available": False, "reason": "labels not arrived yet (delayed labels)"}
    perf_drop_norm = performance_drop(performance, baseline_performance)
    if performance.get("available") and baseline_performance and baseline_performance.get("available"):
        if performance["problem_type"] == "classification":
            raw = (baseline_performance["f1"] - performance["f1"]) / max(baseline_performance["f1"], 1e-9)
            evidence = f"F1 {baseline_performance['f1']} -> {performance['f1']}"
        else:
            raw = (performance["rmse"] - baseline_performance["rmse"]) / max(
                baseline_performance["rmse"], 1e-9
            )
            evidence = f"RMSE {baseline_performance['rmse']} -> {performance['rmse']}"
    else:
        raw, evidence = 0.0, "performance baseline unavailable"

    schema_error_rate = len(dq["missing_columns"]) / max(len(feature_cols), 1)
    fallback_share = (
        np.mean([f["importance_source"] == "fallback_equal" for f in features]) if features else 0.0
    )
    confidence = confidence_score(len(current), schema_error_rate, float(fallback_share))

    pred_component = prediction_drift["drift_score"] if prediction_drift else 0.0
    severity_raw = 100 * (
        0.35 * weighted_drift + 0.25 * pred_component + 0.25 * perf_drop_norm + 0.15 * dq["issue_score"]
    )
    # confidence factor: low confidence dampens, never inflates beyond raw
    severity = round(float(severity_raw * (0.5 + 0.5 * confidence["score"])), 1)
    band = severity_band(severity)

    segments = _segment_analysis(reference, current, feature_cols, config.get("segment_column"), importances)
    seg_lift = 1.0
    seg_sev = [s["severity"] for s in segments if s.get("severity") is not None]
    if seg_sev and severity > 0:
        seg_lift = float(min(2.0, max(0.5, max(seg_sev) / max(severity, 1))))
    dq_features = {i.get("feature") for i in dq["issues"]}
    for f in features:
        penalty = 1.5 if f["feature"] in dq_features else 1.0
        f["root_cause_score"] = round(
            f["drift_score"] * (f["importance"] if f["importance"] is not None else 1.0) * penalty * seg_lift,
            4,
        )
    features_sorted = sorted(features, key=lambda f: -f["root_cause_score"])

    ctx = {
        "features": features,
        "performance": performance,
        "performance_drop_raw": float(raw),
        "performance_evidence": evidence,
        "data_quality": dq,
        "prediction_drift": prediction_drift,
        "segments": segments,
        "severity": severity,
        "prior_severities": prior_severities or [],
    }
    recommendations = _recommendations(ctx)

    drifted = [f for f in features if f["drifted"]]
    return {
        "severity": severity,
        "band": band,
        "confidence": confidence,
        "summary": {
            "reference_rows": len(reference),
            "current_rows": len(current),
            "features_monitored": len(features),
            "features_drifted": len(drifted),
            "weighted_drift_share": round(drifted_weight, 4),
            "dataset_drifted": bool(drifted_weight >= 0.3),
            "top_drivers": [f["feature"] for f in features_sorted[:3] if f["drift_score"] > 0],
        },
        "severity_components": {
            "weighted_feature_drift": round(weighted_drift, 4),
            "prediction_drift": round(pred_component, 4),
            "performance_drop": round(perf_drop_norm, 4),
            "data_quality_issues": dq["issue_score"],
            "weights": {"feature": 0.35, "prediction": 0.25, "performance": 0.25, "data_quality": 0.15},
        },
        "features": features_sorted,
        "prediction_drift": prediction_drift,
        "performance": performance,
        "performance_baseline": baseline_performance,
        "data_quality": dq,
        "segments": segments,
        "recommendations": recommendations,
    }
