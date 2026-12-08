"""ML drift monitoring with PSI and the Kolmogorov-Smirnov statistic.

Real-data validation uses the UCI Air Quality dataset: hourly sensor
readings split into an early reference window and a late current window.
"""

import io
import urllib.request
import zipfile

import numpy as np

AIRQ_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip"


def psi(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_statistic(a, b):
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    vals = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(a, vals, side="right") / len(a)
    cb = np.searchsorted(b, vals, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def drift_report(reference, current, psi_threshold=0.2, ks_threshold=0.2):
    p, k = psi(reference, current), ks_statistic(reference, current)
    return {
        "psi": round(p, 4),
        "ks_statistic": round(k, 4),
        "drift_detected": bool(p > psi_threshold or k > ks_threshold),
        "psi_threshold": psi_threshold,
        "ks_threshold": ks_threshold,
        "n_reference": len(reference),
        "n_current": len(current),
    }


def load_air_quality():
    """Download UCI Air Quality and return {feature: np.array} (missing removed per feature)."""
    req = urllib.request.Request(AIRQ_URL, headers={"User-Agent": "Mozilla/5.0"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()))
    lines = [ln for ln in z.read("AirQualityUCI.csv").decode("latin-1").splitlines() if ln.strip()]
    head = lines[0].split(";")
    cols = {h: [] for h in head}
    for line in lines[1:]:
        p = line.split(";")
        if len(p) < len(head):
            continue
        for i, h in enumerate(head):
            try:
                cols[h].append(float(p[i].replace(",", ".")))
            except ValueError:
                cols[h].append(np.nan)
    return {k: np.array(v) for k, v in cols.items()}


def real_feature_drift(window=1500):
    cols = load_air_quality()
    out = {}
    for f in ["CO(GT)", "NOx(GT)", "NO2(GT)", "T", "RH"]:
        v = cols[f]
        v = v[(v != -200) & ~np.isnan(v)]
        out[f] = drift_report(v[:window], v[-window:])
    return out
