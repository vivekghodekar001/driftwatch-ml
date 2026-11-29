import numpy as np
from fastapi.testclient import TestClient
from driftwatch.core import psi, ks_statistic, drift_report
from driftwatch.app import app

rng = np.random.default_rng(0)
REF = rng.normal(0, 1, 500)

def test_psi_identical_is_small():
    assert psi(REF, REF.copy()) < 0.01

def test_ks_identical_is_zero():
    assert ks_statistic(REF, REF.copy()) == 0.0

def test_shift_detected():
    rep = drift_report(REF, rng.normal(2.0, 1.0, 500))
    assert rep["drift_detected"] is True and rep["psi"] > 0.2

def test_api_health_and_drift():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/drift", json={"reference": REF.tolist(),
                                    "current": (REF + 2).tolist()})
    assert r.status_code == 200 and r.json()["drift_detected"] is True
