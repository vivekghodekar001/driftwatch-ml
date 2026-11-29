import numpy as np

def psi(reference, current, bins=10):
    # Population Stability Index between two 1-D samples.
    ref = np.asarray(reference, dtype=float); cur = np.asarray(current, dtype=float)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    r = np.histogram(ref, bins=edges)[0] / len(ref)
    c = np.histogram(cur, bins=edges)[0] / len(cur)
    r = np.clip(r, 1e-6, None); c = np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))

def ks_statistic(a, b):
    # Two-sample Kolmogorov-Smirnov D statistic (no scipy needed).
    a = np.sort(np.asarray(a, dtype=float)); b = np.sort(np.asarray(b, dtype=float))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))

def drift_report(reference, current, psi_threshold=0.2, ks_threshold=0.2):
    p = psi(reference, current); d = ks_statistic(reference, current)
    drift = bool(p > psi_threshold or d > ks_threshold)
    return {"psi": round(p, 4), "ks_statistic": round(d, 4),
            "drift_detected": drift,
            "psi_threshold": psi_threshold, "ks_threshold": ks_threshold,
            "n_reference": int(len(reference)), "n_current": int(len(current))}
