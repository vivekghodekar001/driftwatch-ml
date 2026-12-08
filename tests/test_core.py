import numpy as np
from fastapi.testclient import TestClient

from driftwatch.app import app
from driftwatch.core import drift_report, ks_statistic, psi

rng = np.random.default_rng(0)
REF = rng.normal(0, 1, 500)


def test_psi_low_for_same_distribution():
    assert psi(REF, rng.normal(0, 1, 500)) < 0.1


def test_psi_high_for_shifted_distribution():
    assert psi(REF, rng.normal(2, 1, 500)) > 0.2


def test_ks_bounds():
    assert 0 <= ks_statistic(REF, REF) < 0.01
    assert ks_statistic(REF, rng.normal(3, 1, 500)) > 0.5


def test_drift_report_and_api():
    rep = drift_report(REF.tolist(), (REF + 2).tolist())
    assert rep["drift_detected"] is True and rep["n_reference"] == 500
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/drift", json={"reference": REF.tolist(), "current": (REF + 2).tolist()})
    assert r.status_code == 200 and r.json()["drift_detected"] is True
