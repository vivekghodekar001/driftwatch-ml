"""Type-aware drift engine for DriftWatch-ML.

Own implementation (no Evidently/NannyML dependency): numeric features get
KS + PSI + normalized Wasserstein, categorical features get Jensen-Shannon
+ chi-square, binary features get a proportion z-test. Every result carries
evidence, a normalized 0-1 drift score, and honest confidence.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from driftwatch.core import ks_statistic, psi

MISSING = {"", "nan", "none", "null", "na", "n/a"}


def _is_missing(v) -> bool:
    return (
        v is None
        or (isinstance(v, str) and v.strip().lower() in MISSING)
        or (isinstance(v, float) and math.isnan(v))
    )


def _to_float(v):
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def infer_type(values: list) -> str:
    """numeric | binary | categorical | low_cardinality_numeric"""
    present = [v for v in values if not _is_missing(v)]
    if not present:
        return "categorical"
    floats = [_to_float(v) for v in present]
    numeric_share = sum(f is not None for f in floats) / len(present)
    uniq = {str(v) for v in present}
    if len(uniq) <= 2:
        return "binary"
    if numeric_share >= 0.9:
        return "low_cardinality_numeric" if len(uniq) <= 10 else "numeric"
    return "categorical"


# --- distribution distances -------------------------------------------------


def wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Exact 1-D Wasserstein-1 distance between two empirical samples."""
    a, b = np.sort(a), np.sort(b)
    vals = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(a, vals, side="right") / len(a)
    cb = np.searchsorted(b, vals, side="right") / len(b)
    widths = np.diff(vals)
    return float(np.sum(np.abs(ca[:-1] - cb[:-1]) * widths))


def _shares(ref: list, cur: list):
    cats = sorted({str(v) for v in ref} | {str(v) for v in cur})
    rc, cc = Counter(str(v) for v in ref), Counter(str(v) for v in cur)
    p = np.array([rc.get(c, 0) for c in cats], dtype=float)
    q = np.array([cc.get(c, 0) for c in cats], dtype=float)
    return cats, p / max(p.sum(), 1), q / max(q.sum(), 1)


def jensen_shannon(ref: list, cur: list) -> float:
    """Jensen-Shannon distance in [0, 1] (sqrt of divergence, base-2)."""
    _, p, q = _shares(ref, cur)
    m = 0.5 * (p + q)

    def kl(x, y):
        mask = x > 0
        return float(np.sum(x[mask] * np.log2(x[mask] / y[mask])))

    return float(math.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))))


def _gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) (Numerical Recipes)."""
    if x < 0 or a <= 0:
        return 1.0
    if x == 0:
        return 1.0
    if x < a + 1:  # series for P, return 1-P
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(500):
            ap += 1
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-12:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    tiny = 1e-300
    b, c, d = x + 1 - a, 1 / tiny, 1.0 / (x + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-12:
            break
    return max(0.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h)


def chi_square(ref: list, cur: list) -> tuple[float, float]:
    """Two-sample chi-square homogeneity test -> (statistic, p_value)."""
    cats, p, q = _shares(ref, cur)
    n_ref, n_cur = len(ref), len(cur)
    stat = 0.0
    for i in range(len(cats)):
        pooled = (p[i] * n_ref + q[i] * n_cur) / (n_ref + n_cur)
        for obs, n in ((p[i] * n_ref, n_ref), (q[i] * n_cur, n_cur)):
            exp = pooled * n
            if exp > 0:
                stat += (obs - exp) ** 2 / exp
    dof = max(1, len(cats) - 1)
    return float(stat), float(_gammaincc(dof / 2, stat / 2))


def ks_pvalue(d: float, n: int, m: int) -> float:
    if d <= 0:
        return 1.0
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    total = 0.0
    for k in range(1, 101):
        total += 2 * (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
    return float(min(1.0, max(0.0, total)))


def proportion_test(ref: list, cur: list) -> dict:
    """Binary feature: positive = the larger sorted category."""
    cats = sorted({str(v) for v in ref} | {str(v) for v in cur})
    pos = cats[-1] if cats else "1"
    p1 = np.mean([str(v) == pos for v in ref]) if ref else 0.0
    p2 = np.mean([str(v) == pos for v in cur]) if cur else 0.0
    n1, n2 = len(ref), len(cur)
    pooled = (p1 * n1 + p2 * n2) / max(n1 + n2, 1)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / max(n1, 1) + 1 / max(n2, 1)), 1e-12))
    z = (p2 - p1) / se
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return {
        "positive_category": pos,
        "ref_rate": float(p1),
        "cur_rate": float(p2),
        "difference": float(p2 - p1),
        "z": float(z),
        "p_value": float(p_value),
    }


# --- per-feature analysis ---------------------------------------------------


def _histogram(ref: np.ndarray, cur: np.ndarray, bins: int = 16) -> dict:
    lo = float(min(ref.min(), cur.min())) if len(ref) and len(cur) else 0.0
    hi = float(max(ref.max(), cur.max())) if len(ref) and len(cur) else 1.0
    if hi == lo:
        hi = lo + 1
    edges = np.linspace(lo, hi, bins + 1)
    rh = np.histogram(ref, edges)[0] / max(len(ref), 1)
    ch = np.histogram(cur, edges)[0] / max(len(cur), 1)
    return {
        "edges": [round(float(e), 4) for e in edges],
        "reference": [round(float(x), 4) for x in rh],
        "current": [round(float(x), 4) for x in ch],
    }


def analyze_feature(name: str, ref_vals: list, cur_vals: list, importance: float | None = None) -> dict:
    ref_present = [v for v in ref_vals if not _is_missing(v)]
    cur_present = [v for v in cur_vals if not _is_missing(v)]
    ftype = infer_type(ref_present + cur_present)
    ref_missing = 1 - len(ref_present) / max(len(ref_vals), 1)
    cur_missing = 1 - len(cur_present) / max(len(cur_vals), 1)
    out = {
        "feature": name,
        "type": ftype,
        "importance": importance,
        "importance_source": "provided" if importance is not None else "fallback_equal",
        "reference": {"n": len(ref_present), "missing_rate": round(ref_missing, 4)},
        "current": {"n": len(cur_present), "missing_rate": round(cur_missing, 4)},
        "missing_delta": round(cur_missing - ref_missing, 4),
    }
    if not ref_present or not cur_present:
        out.update(
            method="insufficient_data",
            drift_score=0.0,
            p_value=None,
            drifted=False,
            severity="unknown",
            evidence={"note": "empty reference or current sample"},
        )
        return out

    if ftype == "numeric":
        ref = np.array([_to_float(v) for v in ref_present if _to_float(v) is not None])
        cur = np.array([_to_float(v) for v in cur_present if _to_float(v) is not None])
        ks = ks_statistic(ref, cur)
        p = psi(ref, cur)
        w = wasserstein(ref, cur)
        iqr = float(np.quantile(ref, 0.75) - np.quantile(ref, 0.25)) or float(ref.std()) or 1.0
        w_norm = w / iqr
        score = max(ks, min(p / 0.5, 1.0), min(w_norm, 1.0))
        out.update(
            method="ks+psi+wasserstein",
            drift_score=round(float(score), 4),
            p_value=round(ks_pvalue(ks, len(ref), len(cur)), 6),
            drifted=bool(p > 0.2 or ks > 0.2 or w_norm > 0.5),
            evidence={
                "psi": round(p, 4),
                "ks": round(ks, 4),
                "wasserstein": round(w, 4),
                "wasserstein_normalized": round(w_norm, 4),
                "thresholds": {"psi": 0.2, "ks": 0.2, "wasserstein_normalized": 0.5},
            },
            distribution=_histogram(ref, cur),
        )
        for key, arr in (("reference", ref), ("current", cur)):
            out[key].update(
                mean=round(float(arr.mean()), 4),
                median=round(float(np.median(arr)), 4),
                p95=round(float(np.quantile(arr, 0.95)), 4),
                std=round(float(arr.std()), 4),
            )
    elif ftype == "binary":
        res = proportion_test(ref_present, cur_present)
        score = min(abs(res["difference"]) / 0.2, 1.0)
        out.update(
            method="proportion_z_test",
            drift_score=round(float(score), 4),
            p_value=round(res["p_value"], 6),
            drifted=bool(abs(res["difference"]) > 0.05 and res["p_value"] < 0.05),
            evidence={k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()},
            distribution={
                "categories": [res["positive_category"], "other"],
                "reference": [round(res["ref_rate"], 4), round(1 - res["ref_rate"], 4)],
                "current": [round(res["cur_rate"], 4), round(1 - res["cur_rate"], 4)],
            },
        )
        out["reference"]["positive_rate"] = round(res["ref_rate"], 4)
        out["current"]["positive_rate"] = round(res["cur_rate"], 4)
    else:  # categorical / low-cardinality numeric
        js = jensen_shannon(ref_present, cur_present)
        stat, p_value = chi_square(ref_present, cur_present)
        cats, rp, cp = _shares(ref_present, cur_present)
        top = sorted(range(len(cats)), key=lambda i: -abs(cp[i] - rp[i]))[:8]
        out.update(
            method="jensen_shannon+chi_square",
            drift_score=round(float(js), 4),
            p_value=round(p_value, 6),
            drifted=bool(js > 0.1 and p_value < 0.05),
            evidence={
                "jensen_shannon": round(js, 4),
                "chi_square": round(stat, 4),
                "categories": len(cats),
                "thresholds": {"jensen_shannon": 0.1},
            },
            distribution={
                "categories": [cats[i] for i in top],
                "reference": [round(float(rp[i]), 4) for i in top],
                "current": [round(float(cp[i]), 4) for i in top],
            },
        )
        out["reference"]["categories"] = len({str(v) for v in ref_present})
        out["current"]["categories"] = len({str(v) for v in cur_present})

    s = out["drift_score"]
    out["severity"] = "high" if s >= 0.5 else "medium" if s >= 0.25 else "low"
    return out


# --- data quality -----------------------------------------------------------


def data_quality(reference: list[dict], current: list[dict], feature_cols: list[str]) -> dict:
    ref_cols = set(reference[0]) if reference else set()
    cur_cols = set(current[0]) if current else set()
    issues = []
    missing_cols = [c for c in feature_cols if c not in cur_cols]
    extra_cols = sorted(cur_cols - ref_cols - set(feature_cols))
    if missing_cols:
        issues.append(
            {
                "check": "missing_columns",
                "severity": "critical",
                "detail": f"Current data is missing required columns: {', '.join(missing_cols)}",
            }
        )
    if extra_cols:
        issues.append(
            {
                "check": "extra_columns",
                "severity": "warning",
                "detail": f"Current data has new columns: {', '.join(extra_cols)}",
            }
        )
    for col in feature_cols:
        if col not in cur_cols or col not in ref_cols:
            continue
        ref_vals = [r.get(col) for r in reference]
        cur_vals = [r.get(col) for r in current]
        ref_type, cur_type = infer_type(ref_vals), infer_type(cur_vals)
        numeric_types = {"numeric", "low_cardinality_numeric"}
        if (ref_type in numeric_types) != (cur_type in numeric_types) and "binary" not in (
            ref_type,
            cur_type,
        ):
            issues.append(
                {
                    "check": "type_mismatch",
                    "severity": "critical",
                    "feature": col,
                    "detail": f"{col} changed type {ref_type} -> {cur_type}",
                }
            )
        ref_miss = np.mean([_is_missing(v) for v in ref_vals]) if ref_vals else 0
        cur_miss = np.mean([_is_missing(v) for v in cur_vals]) if cur_vals else 0
        if cur_miss - ref_miss > 0.05:
            issues.append(
                {
                    "check": "missing_rate_spike",
                    "severity": "warning",
                    "feature": col,
                    "detail": f"{col} missing rate {ref_miss:.1%} -> {cur_miss:.1%}",
                }
            )
        cur_present = [str(v) for v in cur_vals if not _is_missing(v)]
        if (
            cur_present
            and len(set(cur_present)) == 1
            and len({str(v) for v in ref_vals if not _is_missing(v)}) > 1
        ):
            issues.append(
                {
                    "check": "constant_column",
                    "severity": "warning",
                    "feature": col,
                    "detail": f"{col} became constant in current data",
                }
            )
    dup_rate = 0.0
    if current:
        keys = [tuple(str(r.get(c)) for c in feature_cols) for r in current]
        dup_rate = 1 - len(set(keys)) / len(keys)
        if dup_rate > 0.05:
            issues.append(
                {
                    "check": "duplicate_rows",
                    "severity": "warning",
                    "detail": f"{dup_rate:.1%} duplicate rows in current batch",
                }
            )
    if len(current) < 100:
        issues.append(
            {
                "check": "small_sample",
                "severity": "warning",
                "detail": (
                    f"Current batch has only {len(current)} rows; results are low confidence below 500."
                ),
            }
        )
    # 0-1 issue score for severity formula
    weights = {"critical": 0.4, "warning": 0.15}
    score = min(1.0, sum(weights.get(i["severity"], 0.1) for i in issues))
    return {
        "issues": issues,
        "issue_score": round(score, 4),
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "duplicate_rate": round(float(dup_rate), 4),
        "blocking": bool(missing_cols),
    }


def confidence_score(current_rows: int, schema_error_rate: float, fallback_share: float = 0.0) -> dict:
    sample_factor = min(1.0, current_rows / 500)
    schema_quality = max(0.0, 1 - schema_error_rate)
    method_quality = 1.0 - 0.3 * fallback_share
    conf = min(1.0, sample_factor * schema_quality * method_quality)
    label = "High" if conf >= 0.75 else "Medium" if conf >= 0.45 else "Low"
    return {
        "score": round(conf, 4),
        "label": label,
        "sample_size_factor": round(sample_factor, 4),
        "schema_quality": round(schema_quality, 4),
        "method_quality": round(method_quality, 4),
    }
