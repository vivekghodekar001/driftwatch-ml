import numpy as np
import pytest

from driftwatch.analysis import analyze_run, severity_band
from driftwatch.engine import (
    analyze_feature,
    chi_square,
    confidence_score,
    data_quality,
    infer_type,
    jensen_shannon,
    ks_pvalue,
    proportion_test,
    wasserstein,
)
from driftwatch.performance import (
    classification_performance,
    performance_drop,
    regression_performance,
)

rng = np.random.default_rng(42)


def test_infer_types():
    assert infer_type(list(rng.normal(0, 1, 200))) == "numeric"
    assert infer_type([0, 1] * 50) == "binary"
    assert infer_type(["a", "b", "c"] * 40) == "categorical"
    assert infer_type([1, 2, 3, 4] * 40) == "low_cardinality_numeric"


def test_wasserstein_zero_and_shift():
    a = rng.normal(0, 1, 500)
    assert wasserstein(a, a) == pytest.approx(0, abs=1e-9)
    assert wasserstein(a, a + 2) == pytest.approx(2, abs=0.05)


def test_jensen_shannon_bounds():
    assert jensen_shannon(["a", "b"] * 100, ["a", "b"] * 100) == pytest.approx(0, abs=1e-9)
    assert jensen_shannon(["a"] * 100, ["b"] * 100) == pytest.approx(1, abs=1e-9)
    mid = jensen_shannon(["a", "b"] * 100, ["a"] * 150 + ["b"] * 50)
    assert 0 < mid < 1


def test_chi_square_detects_shift():
    stat, p = chi_square(["a", "b"] * 200, ["a"] * 360 + ["b"] * 40)
    assert stat > 50 and p < 0.001
    _, p_same = chi_square(["a", "b"] * 200, ["a", "b"] * 200)
    assert p_same > 0.9


def test_ks_pvalue():
    assert ks_pvalue(0.0, 100, 100) == 1.0
    assert ks_pvalue(0.5, 200, 200) < 0.001


def test_proportion_test():
    res = proportion_test([0, 1] * 250, [1] * 400 + [0] * 100)
    assert res["difference"] == pytest.approx(0.3, abs=0.01)
    assert res["p_value"] < 0.001


def test_analyze_numeric_feature_drift():
    ref = list(rng.normal(100, 10, 800))
    same = analyze_feature("amount", ref, list(rng.normal(100, 10, 800)), 0.3)
    shifted = analyze_feature("amount", ref, list(rng.normal(140, 10, 800)), 0.3)
    assert not same["drifted"]
    assert shifted["drifted"] and shifted["drift_score"] > same["drift_score"]
    assert shifted["evidence"]["psi"] > 0.2
    assert len(shifted["distribution"]["reference"]) == 16


def test_analyze_categorical_and_binary():
    cat = analyze_feature("channel", ["card", "upi"] * 300, ["upi"] * 540 + ["card"] * 60)
    assert cat["type"] == "binary" or cat["drifted"]
    cat3 = analyze_feature("merchant", ["a", "b", "c"] * 200, ["a"] * 500 + ["b"] * 50 + ["c"] * 50)
    assert cat3["drifted"] and cat3["method"].startswith("jensen")
    binary = analyze_feature("is_weekend", [0, 1] * 300, [1] * 450 + [0] * 150)
    assert binary["type"] == "binary" and binary["drifted"]


def test_missing_and_empty_feature():
    f = analyze_feature("x", [1.0] * 100, [None] * 100)
    assert f["method"] == "insufficient_data" and not f["drifted"]
    f2 = analyze_feature("x", list(rng.normal(0, 1, 500)), [None] * 200 + list(rng.normal(0, 1, 300)))
    assert f2["missing_delta"] == pytest.approx(0.4, abs=0.01)


def test_data_quality_checks():
    ref = [{"a": float(i), "b": "x"} for i in range(200)]
    cur = [{"a": 1.0} for _ in range(200)]  # b missing, a constant
    dq = data_quality(ref, cur, ["a", "b"])
    checks = {i["check"] for i in dq["issues"]}
    assert "missing_columns" in checks and dq["blocking"]
    assert "constant_column" in checks
    small = data_quality(ref, ref[:50], ["a", "b"])
    assert any(i["check"] == "small_sample" for i in small["issues"])


def test_confidence_score():
    high = confidence_score(2000, 0.0)
    low = confidence_score(50, 0.0)
    assert high["label"] == "High" and low["label"] == "Low"
    assert confidence_score(2000, 0.5)["score"] < high["score"]


def test_severity_bands():
    assert severity_band(10) == "Stable"
    assert severity_band(45) == "Watch"
    assert severity_band(70) == "Investigate"
    assert severity_band(95) == "Critical"


def _rows(n, shift=0.0, label_noise=0.0, seed=1):
    r = np.random.default_rng(seed)
    amount = r.normal(100 + shift, 15, n)
    channel = r.choice(["card", "upi"], n, p=[0.6, 0.4])
    score = 1 / (1 + np.exp(-(amount - 115) / 20))
    label = (r.random(n) < np.clip(score + r.normal(0, label_noise, n), 0, 1)).astype(int)
    return [
        {
            "amount": float(amount[i]),
            "channel": channel[i],
            "prediction": int(score[i] > 0.5),
            "prediction_score": float(score[i]),
            "label": int(label[i]),
        }
        for i in range(n)
    ]


CONFIG = {
    "feature_columns": ["amount"],
    "importances": {"amount": 0.8},
    "prediction_column": "prediction",
    "score_column": "prediction_score",
    "label_column": "label",
    "segment_column": "channel",
    "problem_type": "classification",
}


def test_analyze_run_stable_vs_drifted():
    ref = _rows(1500, seed=2)
    stable = analyze_run(ref, _rows(1000, seed=3), CONFIG)
    drifted = analyze_run(ref, _rows(1000, shift=60, seed=4), CONFIG)
    assert drifted["severity"] > stable["severity"] + 15
    assert drifted["summary"]["features_drifted"] >= 1
    assert drifted["prediction_drift"]["drift_score"] > 0.2
    assert drifted["segments"] and drifted["recommendations"]
    assert drifted["features"][0]["root_cause_score"] > 0


def test_recommendation_schema_fix_first():
    ref = _rows(800, seed=5)
    cur = [{k: v for k, v in r.items() if k != "amount"} for r in _rows(800, seed=6)]
    report = analyze_run(ref, cur, CONFIG)
    assert report["recommendations"][0]["type"] == "schema_fix"
    assert report["data_quality"]["blocking"]


def test_recommendation_watch_when_performance_stable():
    ref = _rows(1500, seed=7)
    baseline = classification_performance([r["label"] for r in ref], [r["prediction"] for r in ref])
    report = analyze_run(ref, _rows(1000, shift=45, seed=8), CONFIG, baseline_performance=baseline)
    types = [r["type"] for r in report["recommendations"]]
    assert any(t in types for t in ("watch_persistence", "retrain_candidate", "segment_investigation"))


def test_classification_performance():
    perf = classification_performance([1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 1, 1], [0.9, 0.4, 0.1, 0.2, 0.8, 0.7])
    assert perf["confusion_matrix"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}
    assert perf["accuracy"] == pytest.approx(4 / 6, abs=0.001)
    assert 0 <= perf["roc_auc"] <= 1


def test_regression_performance_and_drop():
    perf = regression_performance([10, 20, 30], [12, 18, 33])
    assert perf["mae"] == pytest.approx(7 / 3, abs=0.01)
    assert perf["r2"] is not None
    base = {"available": True, "problem_type": "classification", "f1": 0.9}
    cur = {"available": True, "problem_type": "classification", "f1": 0.72}
    assert performance_drop(cur, base) == pytest.approx(1.0, abs=0.01)
    assert performance_drop(base, base) == 0.0
    assert performance_drop({"available": False}, base) == 0.0
