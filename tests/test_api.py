import os

import pytest
from fastapi.testclient import TestClient

os.environ["DATABASE_URL"] = "sqlite:////tmp/driftwatch-test.db"
os.environ["DRIFTWATCH_SEED"] = "1"
if os.path.exists("/tmp/driftwatch-test.db"):
    os.remove("/tmp/driftwatch-test.db")

from driftwatch.app import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def csv_text(shift=0, n=600, drop_amount=False):
    lines = [
        "channel,prediction,label" if drop_amount else "amount,channel,prediction,prediction_score,label"
    ]
    for i in range(n):
        amount = 100 + shift + (i % 50)
        pred = 1 if amount > 130 else 0
        label = 1 if (i % 7 == 0 or amount > 145) else 0
        channel = "upi" if i % 3 else "card"
        if drop_amount:
            lines.append(f"{channel},{pred},{label}")
        else:
            lines.append(f"{amount},{channel},{pred},{amount / 200:.3f},{label}")
    return "\n".join(lines)


def make_project(client, name="Test model"):
    r = client.post(
        "/api/v1/projects",
        json={
            "name": name,
            "config": {
                "prediction_column": "prediction",
                "score_column": "prediction_score",
                "label_column": "label",
                "segment_column": "channel",
            },
        },
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_meta_endpoints(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"
    assert client.get("/version").json()["version"] == "2.0.0"
    assert client.get("/").status_code == 200
    assert "DriftWatch" in client.get("/").text


def test_legacy_drift_endpoint(client):
    ref = [float(i % 50) for i in range(500)]
    r = client.post("/drift", json={"reference": ref, "current": [x + 40 for x in ref]})
    assert r.status_code == 200 and r.json()["drift_detected"] is True
    small = client.post("/drift", json={"reference": [1, 2], "current": [1, 2]})
    assert small.status_code == 422


def test_seeded_demo_projects(client):
    projects = client.get("/api/v1/projects").json()["projects"]
    names = {p["name"] for p in projects}
    assert {
        "Fraud Detection Monitor",
        "Air Quality Sensor Monitor",
        "E-commerce Churn Monitor",
        "Credit Risk Monitor",
    } <= names
    for p in projects[:4]:
        assert p["run_count"] >= 6
        runs = client.get(f"/api/v1/projects/{p['id']}/runs").json()["runs"]
        assert len(runs) == p["run_count"]


def test_full_flow_create_upload_run_export(client):
    p = make_project(client)
    r = client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "ref.csv", "kind": "reference", "csv_text": csv_text(0)},
    )
    assert r.status_code == 200 and r.json()["row_count"] == 600
    client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "cur.csv", "kind": "current", "csv_text": csv_text(0)},
    )
    run1 = client.post(f"/api/v1/projects/{p['id']}/runs", json={}).json()
    assert run1["severity"] < 30
    # changed input must change results
    client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "cur2.csv", "kind": "current", "csv_text": csv_text(400)},
    )
    run2 = client.post(f"/api/v1/projects/{p['id']}/runs", json={}).json()
    assert run2["severity"] > run1["severity"] + 10
    assert run2["report"]["summary"]["features_drifted"] >= 1
    feats = client.get(f"/api/v1/runs/{run2['id']}/features").json()["features"]
    assert feats and feats[0]["feature"] == "amount"
    assert client.get(f"/api/v1/runs/{run2['id']}/segments").json()["segments"]
    assert client.get(f"/api/v1/runs/{run2['id']}/recommendations").json()["recommendations"]
    exp = client.get(f"/api/v1/runs/{run2['id']}/export.json")
    assert exp.status_code == 200 and exp.json()["id"] == run2["id"]
    exp_csv = client.get(f"/api/v1/runs/{run2['id']}/export.csv")
    assert "amount" in exp_csv.text and "drift_score" in exp_csv.text


def test_schema_mismatch_and_validation(client):
    p = make_project(client, "Schema test")
    client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "ref", "kind": "reference", "csv_text": csv_text(0)},
    )
    up = client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "cur", "kind": "current", "csv_text": csv_text(0, drop_amount=True)},
    ).json()
    assert any("amount" in w for w in up["warnings"])
    run = client.post(f"/api/v1/projects/{p['id']}/runs", json={}).json()
    assert run["report"]["data_quality"]["blocking"] is True
    assert run["report"]["recommendations"][0]["type"] == "schema_fix"
    tiny = client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "tiny", "kind": "current", "csv_text": "a,b\n1,2"},
    )
    assert tiny.status_code == 422
    bad = client.post("/api/v1/datasets/validate", json={"name": "x", "kind": "current", "csv_text": ""})
    assert bad.status_code in (200, 422)


def test_delayed_labels_backfill(client):
    p = make_project(client, "Delayed labels")
    client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "ref", "kind": "reference", "csv_text": csv_text(0)},
    )
    # current without labels: strip label column values by using header trick
    lines = csv_text(50).splitlines()
    header = lines[0].replace(",label", "")
    body = [",".join(ln.split(",")[:-1]) for ln in lines[1:]]
    client.post(
        f"/api/v1/projects/{p['id']}/datasets",
        json={"name": "cur", "kind": "current", "csv_text": "\n".join([header] + body)},
    )
    run = client.post(f"/api/v1/projects/{p['id']}/runs", json={}).json()
    labels = "label\n" + "\n".join("1" if i % 4 == 0 else "0" for i in range(600))
    r = client.post(f"/api/v1/runs/{run['id']}/labels", json={"csv_text": labels})
    assert r.status_code == 200
    assert r.json()["performance"]["available"] is True
    assert "f1" in r.json()["performance"]
    bad = client.post(f"/api/v1/runs/{run['id']}/labels", json={"csv_text": "x\n1\n2"})
    assert bad.status_code == 422


def test_alert_lifecycle_and_webhook(client):
    alerts = client.get("/api/v1/alerts").json()["alerts"]
    assert alerts, "seeded projects should produce alerts"
    a = alerts[0]
    r = client.patch(f"/api/v1/alerts/{a['id']}", json={"status": "acknowledged"})
    assert r.json()["status"] == "acknowledged"
    r = client.patch(f"/api/v1/alerts/{a['id']}", json={"status": "resolved"})
    assert r.json()["status"] == "resolved"
    assert client.patch(f"/api/v1/alerts/{a['id']}", json={"status": "bogus"}).status_code == 422
    hook = client.post("/api/v1/webhooks/test", json={}).json()
    assert hook["simulation"] is True and hook["delivered"] is False
    assert "DriftWatch" in hook["payload"]["text"]


def test_schedule_simulation(client):
    projects = client.get("/api/v1/projects").json()["projects"]
    fraud = next(p for p in projects if p["name"] == "Fraud Detection Monitor")
    r = client.post(f"/api/v1/projects/{fraud['id']}/schedule/simulate", json={})
    assert r.status_code == 200
    assert r.json()["trigger"] == "scheduled_simulation"


def test_api_key_auth(client, monkeypatch):
    monkeypatch.setenv("DRIFTWATCH_API_KEY", "secret-test-key")
    assert client.get("/api/v1/projects").status_code == 401
    ok = client.get("/api/v1/projects", headers={"X-API-Key": "secret-test-key"})
    assert ok.status_code == 200
    monkeypatch.delenv("DRIFTWATCH_API_KEY")


def test_not_found(client):
    assert client.get("/api/v1/projects/nope").status_code == 404
    assert client.get("/api/v1/runs/nope").status_code == 404
