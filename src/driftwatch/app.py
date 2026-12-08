"""DriftWatch-ML API: production-style ML observability platform.

Legacy POST /drift + GET /health stay working; the platform API lives
under /api/v1. Dashboard is served at / from the packaged HTML file.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from driftwatch.analysis import analyze_run
from driftwatch.core import drift_report
from driftwatch.performance import classification_performance, regression_performance
from driftwatch.store import Alert, AuditLog, Dataset, Project, Run, init_db, session

VERSION = "2.0.0"
app = FastAPI(
    title="DriftWatch-ML",
    description="ML observability: data drift, prediction drift and "
    "delayed-label performance degradation for tabular models.",
    version=VERSION,
)


@app.on_event("startup")
def _startup():
    init_db()
    if os.environ.get("DRIFTWATCH_SEED", "1") == "1":
        from driftwatch.seed import seed_demo_data

        seed_demo_data()


def error(code: str, message: str, status: int = 400, details: dict | None = None):
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": message, "details": details or {}}}
    )


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.environ.get("DRIFTWATCH_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="valid X-API-Key header required")
    return True


def parse_csv(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header row")
    rows = []
    for raw in reader:
        row = {}
        for k, v in raw.items():
            if k is None:
                continue
            key = k.strip()
            if v is None or v.strip() == "":
                row[key] = None
                continue
            try:
                row[key] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError:
                row[key] = v.strip()
        rows.append(row)
    return rows


def project_dict(db, p: Project) -> dict:
    runs = db.query(Run).filter_by(project_id=p.id).order_by(Run.created_at).all()
    open_alerts = db.query(Alert).filter_by(project_id=p.id, status="open").count()
    latest = runs[-1] if runs else None
    return {
        "id": p.id,
        "name": p.name,
        "model_type": p.model_type,
        "problem_type": p.problem_type,
        "environment": p.environment,
        "description": p.description,
        "provenance": p.provenance,
        "config": p.config,
        "archived": bool(p.archived),
        "created_at": p.created_at.isoformat() if p.created_at else None,
        "run_count": len(runs),
        "open_alerts": open_alerts,
        "latest_run": (
            {
                "id": latest.id,
                "severity": latest.severity,
                "band": latest.band,
                "created_at": latest.created_at.isoformat(),
            }
            if latest
            else None
        ),
    }


def run_dict(r: Run, full: bool = False) -> dict:
    out = {
        "id": r.id,
        "project_id": r.project_id,
        "trigger": r.trigger,
        "status": r.status,
        "severity": r.severity,
        "band": r.band,
        "reference_dataset_id": r.reference_dataset_id,
        "current_dataset_id": r.current_dataset_id,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }
    if full:
        out["report"] = r.report
    else:
        rep = r.report
        out["summary"] = rep.get("summary", {})
        out["confidence"] = rep.get("confidence", {})
        perf = rep.get("performance", {})
        out["performance"] = {k: perf.get(k) for k in ("available", "f1", "accuracy", "rmse", "mae", "r2")}
        pred = rep.get("prediction_drift")
        out["prediction_drift_score"] = pred["drift_score"] if pred else None
    return out


def alert_dict(db, a: Alert) -> dict:
    project = db.get(Project, a.project_id)
    return {
        "id": a.id,
        "project_id": a.project_id,
        "project_name": project.name if project else None,
        "run_id": a.run_id,
        "severity": a.severity,
        "title": a.title,
        "message": a.message,
        "status": a.status,
        "created_at": a.created_at.isoformat() if a.created_at else None,
    }


def _audit(db, action: str, resource: str = ""):
    db.add(AuditLog(action=action, resource=resource))


def _baseline_performance(project: Project, reference: list[dict]):
    cfg = project.config
    if not cfg.get("label_column") or not cfg.get("prediction_column"):
        return None
    labels = [r.get(cfg["label_column"]) for r in reference]
    preds = [r.get(cfg["prediction_column"]) for r in reference]
    if not any(v is not None for v in labels):
        return None
    if cfg.get("problem_type") == "regression":
        return regression_performance(labels, preds)
    scores = [r.get(cfg["score_column"]) for r in reference] if cfg.get("score_column") else None
    return classification_performance(labels, preds, scores)


def _create_run(db, project: Project, ref_ds: Dataset, cur_ds: Dataset, trigger: str) -> Run:
    prior = [
        r.severity for r in db.query(Run).filter_by(project_id=project.id).order_by(Run.created_at).all()
    ]
    report = analyze_run(
        ref_ds.rows,
        cur_ds.rows,
        project.config,
        baseline_performance=_baseline_performance(project, ref_ds.rows),
        prior_severities=prior,
    )
    run = Run(
        project_id=project.id,
        reference_dataset_id=ref_ds.id,
        current_dataset_id=cur_ds.id,
        trigger=trigger,
        severity=report["severity"],
        band=report["band"],
        report_json=json.dumps(report),
    )
    db.add(run)
    db.flush()
    if report["severity"] > 30 or report["data_quality"]["blocking"]:
        sev = "critical" if report["severity"] > 80 or report["data_quality"]["blocking"] else "warning"
        top = ", ".join(report["summary"]["top_drivers"][:3])
        db.add(
            Alert(
                project_id=project.id,
                run_id=run.id,
                severity=sev,
                title=f"{report['band']}: severity {report['severity']:.0f}/100",
                message=(
                    f"{report['summary']['features_drifted']}/"
                    f"{report['summary']['features_monitored']} features drifted. "
                    f"Top drivers: {top}. {report['recommendations'][0]['message']}"
                ),
            )
        )
    _audit(db, "run.created", run.id)
    db.commit()
    db.refresh(run)
    return run


class DriftRequest(BaseModel):
    reference: list[float]
    current: list[float]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    try:
        db = session()
        db.query(Project).count()
        db.close()
        return {"status": "ready", "database": "ok"}
    except Exception as exc:  # pragma: no cover
        return error("NOT_READY", str(exc), 503)


@app.get("/version")
def version():
    return {
        "service": "driftwatch-ml",
        "version": VERSION,
        "git_sha": os.environ.get("VERCEL_GIT_COMMIT_SHA", "local"),
    }


@app.post("/drift")
def drift(req: DriftRequest):
    if len(req.reference) < 10 or len(req.current) < 10:
        return error("SAMPLE_TOO_SMALL", "Provide at least 10 values per sample.", 422)
    return drift_report(req.reference, req.current)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    html = (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


class ProjectCreate(BaseModel):
    name: str
    problem_type: str = "classification"
    environment: str = "production"
    description: str = ""
    config: dict = Field(default_factory=dict)


@app.post("/api/v1/projects", dependencies=[Depends(require_api_key)])
def create_project(body: ProjectCreate):
    cfg = body.config or {}
    cfg.setdefault("problem_type", body.problem_type)
    cfg.setdefault("feature_columns", [])
    db = session()
    p = Project(
        name=body.name,
        problem_type=body.problem_type,
        environment=body.environment,
        description=body.description,
        config_json=json.dumps(cfg),
    )
    db.add(p)
    db.flush()
    _audit(db, "project.created", p.id)
    db.commit()
    db.refresh(p)
    out = project_dict(db, p)
    db.close()
    return out


@app.get("/api/v1/projects", dependencies=[Depends(require_api_key)])
def list_projects():
    db = session()
    out = [
        project_dict(db, p)
        for p in db.query(Project).filter_by(archived=0).order_by(Project.created_at).all()
    ]
    db.close()
    return {"projects": out}


@app.get("/api/v1/projects/{project_id}", dependencies=[Depends(require_api_key)])
def get_project(project_id: str):
    db = session()
    p = db.get(Project, project_id)
    if not p:
        db.close()
        return error("NOT_FOUND", "Project not found.", 404)
    out = project_dict(db, p)
    db.close()
    return out


@app.patch("/api/v1/projects/{project_id}", dependencies=[Depends(require_api_key)])
def update_project(project_id: str, body: dict):
    db = session()
    p = db.get(Project, project_id)
    if not p:
        db.close()
        return error("NOT_FOUND", "Project not found.", 404)
    if "config" in body:
        cfg = p.config
        cfg.update(body["config"])
        p.config_json = json.dumps(cfg)
    for field in ("name", "description", "environment"):
        if field in body:
            setattr(p, field, body[field])
    db.commit()
    out = project_dict(db, p)
    db.close()
    return out


@app.delete("/api/v1/projects/{project_id}", dependencies=[Depends(require_api_key)])
def archive_project(project_id: str):
    db = session()
    p = db.get(Project, project_id)
    if not p:
        db.close()
        return error("NOT_FOUND", "Project not found.", 404)
    p.archived = 1
    db.commit()
    db.close()
    return {"archived": True, "id": project_id}


class DatasetCreate(BaseModel):
    name: str = "dataset"
    kind: str
    csv_text: str


def _store_dataset(db, project: Project, name: str, kind: str, rows: list[dict]):
    if kind not in ("reference", "current", "labels"):
        return None, error("INVALID_KIND", "kind must be reference, current or labels.", 422)
    if len(rows) < 10:
        return None, error(
            "SAMPLE_TOO_SMALL", f"Dataset has {len(rows)} rows; at least 10 are required.", 422
        )
    cfg = project.config
    columns = list(rows[0]) if rows else []
    if kind == "reference" and not cfg.get("feature_columns"):
        excluded = {
            cfg.get("prediction_column"),
            cfg.get("label_column"),
            cfg.get("score_column"),
            cfg.get("segment_column"),
        }
        cfg["feature_columns"] = [c for c in columns if c not in excluded]
        project.config_json = json.dumps(cfg)
    ds = Dataset(
        project_id=project.id,
        name=name,
        kind=kind,
        row_count=len(rows),
        columns_json=json.dumps(columns),
        rows_json=json.dumps(rows),
    )
    db.add(ds)
    db.flush()
    _audit(db, "dataset.uploaded", ds.id)
    db.commit()
    db.refresh(ds)
    warnings = []
    if kind == "current":
        missing = [c for c in cfg.get("feature_columns", []) if c not in columns]
        if missing:
            warnings.append(f"Missing required columns: {', '.join(missing)}")
    return {
        "id": ds.id,
        "project_id": project.id,
        "name": name,
        "kind": kind,
        "row_count": len(rows),
        "columns": columns,
        "warnings": warnings,
    }, None


@app.post("/api/v1/projects/{project_id}/datasets", dependencies=[Depends(require_api_key)])
def upload_dataset(project_id: str, body: DatasetCreate):
    db = session()
    p = db.get(Project, project_id)
    if not p:
        db.close()
        return error("NOT_FOUND", "Project not found.", 404)
    try:
        rows = parse_csv(body.csv_text)
    except ValueError as exc:
        db.close()
        return error("INVALID_CSV", str(exc), 422)
    out, err = _store_dataset(db, p, body.name, body.kind, rows)
    db.close()
    return err or out


@app.post("/api/v1/projects/{project_id}/datasets/upload", dependencies=[Depends(require_api_key)])
async def upload_dataset_file(project_id: str, kind: str = "current", file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8", errors="replace")
    db = session()
    p = db.get(Project, project_id)
    if not p:
        db.close()
        return error("NOT_FOUND", "Project not found.", 404)
    try:
        rows = parse_csv(text)
    except ValueError as exc:
        db.close()
        return error("INVALID_CSV", str(exc), 422)
    out, err = _store_dataset(db, p, file.filename or "upload.csv", kind, rows)
    db.close()
    return err or out


@app.get("/api/v1/projects/{project_id}/datasets", dependencies=[Depends(require_api_key)])
def list_datasets(project_id: str):
    db = session()
    out = [
        {
            "id": d.id,
            "name": d.name,
            "kind": d.kind,
            "row_count": d.row_count,
            "columns": d.columns,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in db.query(Dataset).filter_by(project_id=project_id).order_by(Dataset.created_at).all()
    ]
    db.close()
    return {"datasets": out}


@app.post("/api/v1/datasets/validate", dependencies=[Depends(require_api_key)])
def validate_dataset(body: DatasetCreate):
    try:
        rows = parse_csv(body.csv_text)
    except ValueError as exc:
        return error("INVALID_CSV", str(exc), 422)
    columns = list(rows[0]) if rows else []
    return {
        "valid": len(rows) >= 10,
        "row_count": len(rows),
        "columns": columns,
        "warnings": [] if len(rows) >= 500 else [f"Only {len(rows)} rows; confidence is low below 500."],
    }


class RunCreate(BaseModel):
    reference_dataset_id: str | None = None
    current_dataset_id: str | None = None
    trigger: str = "manual"


@app.post("/api/v1/projects/{project_id}/runs", dependencies=[Depends(require_api_key)])
def create_run(project_id: str, body: RunCreate):
    db = session()
    p = db.get(Project, project_id)
    if not p:
        db.close()
        return error("NOT_FOUND", "Project not found.", 404)

    def pick(kind, ds_id):
        if ds_id:
            return db.get(Dataset, ds_id)
        return (
            db.query(Dataset)
            .filter_by(project_id=project_id, kind=kind)
            .order_by(Dataset.created_at.desc())
            .first()
        )

    ref_ds = pick("reference", body.reference_dataset_id)
    cur_ds = pick("current", body.current_dataset_id)
    if not ref_ds or not cur_ds:
        db.close()
        return error(
            "MISSING_DATASETS", "Upload a reference and a current dataset before running analysis.", 422
        )
    run = _create_run(db, p, ref_ds, cur_ds, body.trigger)
    out = run_dict(run, full=True)
    db.close()
    return out


@app.post("/api/v1/projects/{project_id}/schedule/simulate", dependencies=[Depends(require_api_key)])
def simulate_schedule(project_id: str):
    """Simulate a scheduled (cron) monitoring run on the latest datasets."""
    return create_run(project_id, RunCreate(trigger="scheduled_simulation"))


@app.get("/api/v1/projects/{project_id}/runs", dependencies=[Depends(require_api_key)])
def list_runs(project_id: str):
    db = session()
    out = [run_dict(r) for r in db.query(Run).filter_by(project_id=project_id).order_by(Run.created_at).all()]
    db.close()
    return {"runs": out}


@app.get("/api/v1/runs/{run_id}", dependencies=[Depends(require_api_key)])
def get_run(run_id: str):
    db = session()
    r = db.get(Run, run_id)
    if not r:
        db.close()
        return error("NOT_FOUND", "Run not found.", 404)
    out = run_dict(r, full=True)
    db.close()
    return out


@app.get("/api/v1/runs/{run_id}/features", dependencies=[Depends(require_api_key)])
def run_features(run_id: str):
    db = session()
    r = db.get(Run, run_id)
    db.close()
    if not r:
        return error("NOT_FOUND", "Run not found.", 404)
    return {"features": r.report.get("features", [])}


@app.get("/api/v1/runs/{run_id}/segments", dependencies=[Depends(require_api_key)])
def run_segments(run_id: str):
    db = session()
    r = db.get(Run, run_id)
    db.close()
    if not r:
        return error("NOT_FOUND", "Run not found.", 404)
    return {"segments": r.report.get("segments", [])}


@app.get("/api/v1/runs/{run_id}/recommendations", dependencies=[Depends(require_api_key)])
def run_recommendations(run_id: str):
    db = session()
    r = db.get(Run, run_id)
    db.close()
    if not r:
        return error("NOT_FOUND", "Run not found.", 404)
    return {"recommendations": r.report.get("recommendations", [])}


@app.get("/api/v1/runs/{run_id}/export.json", dependencies=[Depends(require_api_key)])
def export_json(run_id: str):
    db = session()
    r = db.get(Run, run_id)
    db.close()
    if not r:
        return error("NOT_FOUND", "Run not found.", 404)
    return JSONResponse(
        run_dict(r, full=True),
        headers={"Content-Disposition": f'attachment; filename="driftwatch-run-{run_id}.json"'},
    )


@app.get("/api/v1/runs/{run_id}/export.csv", dependencies=[Depends(require_api_key)])
def export_csv(run_id: str):
    db = session()
    r = db.get(Run, run_id)
    db.close()
    if not r:
        return error("NOT_FOUND", "Run not found.", 404)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "feature",
            "type",
            "method",
            "drift_score",
            "p_value",
            "drifted",
            "importance",
            "missing_delta",
            "root_cause_score",
        ]
    )
    for f in r.report.get("features", []):
        w.writerow(
            [
                f["feature"],
                f["type"],
                f["method"],
                f["drift_score"],
                f.get("p_value"),
                f["drifted"],
                f.get("importance"),
                f["missing_delta"],
                f.get("root_cause_score"),
            ]
        )
    return PlainTextResponse(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="driftwatch-run-{run_id}.csv"'},
    )


class LabelsUpload(BaseModel):
    csv_text: str


@app.post("/api/v1/runs/{run_id}/labels", dependencies=[Depends(require_api_key)])
def upload_delayed_labels(run_id: str, body: LabelsUpload):
    """Backfill delayed-label performance for a completed run."""
    db = session()
    r = db.get(Run, run_id)
    if not r:
        db.close()
        return error("NOT_FOUND", "Run not found.", 404)
    project = db.get(Project, r.project_id)
    cfg = project.config
    label_col = cfg.get("label_column", "label")
    pred_col = cfg.get("prediction_column", "prediction")
    try:
        rows = parse_csv(body.csv_text)
    except ValueError as exc:
        db.close()
        return error("INVALID_CSV", str(exc), 422)
    if not rows or label_col not in rows[0]:
        db.close()
        return error(
            "SCHEMA_MISMATCH",
            f"Labels CSV must contain a '{label_col}' column.",
            422,
            {"missing_columns": [label_col]},
        )
    cur_ds = db.get(Dataset, r.current_dataset_id)
    preds = (
        [row.get(pred_col) for row in rows]
        if pred_col in rows[0]
        else [row.get(pred_col) for row in cur_ds.rows[: len(rows)]]
    )
    labels = [row.get(label_col) for row in rows]
    if cfg.get("problem_type") == "regression":
        perf = regression_performance(labels, preds)
    else:
        scores = (
            [row.get(cfg["score_column"]) for row in rows] if cfg.get("score_column") in rows[0] else None
        )
        perf = classification_performance(labels, preds, scores)
    report = r.report
    report["performance"] = perf
    report["delayed_labels"] = {"rows": len(rows), "backfilled": True}
    r.report_json = json.dumps(report)
    _audit(db, "run.labels_backfilled", r.id)
    db.commit()
    out = {"run_id": r.id, "performance": perf}
    db.close()
    return out


@app.get("/api/v1/alerts", dependencies=[Depends(require_api_key)])
def list_alerts(status: str | None = None):
    db = session()
    q = db.query(Alert)
    if status:
        q = q.filter_by(status=status)
    out = [alert_dict(db, a) for a in q.order_by(Alert.created_at.desc()).limit(100).all()]
    db.close()
    return {"alerts": out}


@app.patch("/api/v1/alerts/{alert_id}", dependencies=[Depends(require_api_key)])
def update_alert(alert_id: str, body: dict):
    db = session()
    a = db.get(Alert, alert_id)
    if not a:
        db.close()
        return error("NOT_FOUND", "Alert not found.", 404)
    new_status = body.get("status")
    if new_status not in ("open", "acknowledged", "resolved"):
        db.close()
        return error("INVALID_STATUS", "status must be open, acknowledged or resolved.", 422)
    a.status = new_status
    _audit(db, f"alert.{new_status}", a.id)
    db.commit()
    out = alert_dict(db, a)
    db.close()
    return out


@app.post("/api/v1/webhooks/test", dependencies=[Depends(require_api_key)])
def webhook_test(body: dict | None = None):
    """Slack-style webhook SIMULATION: returns the payload that would be sent.
    Nothing is actually delivered (no SSRF surface in the public demo)."""
    db = session()
    latest = db.query(Alert).order_by(Alert.created_at.desc()).first()
    payload = {
        "simulation": True,
        "channel": "#ml-alerts",
        "text": (
            f"DriftWatch-ML {latest.severity.title()} Alert\n{latest.title}\n{latest.message}"
            if latest
            else "DriftWatch-ML test alert — no alerts yet."
        ),
        "blocks": [
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": latest.message if latest else "Test webhook payload."},
            }
        ],
    }
    db.close()
    return {"delivered": False, "simulation": True, "payload": payload}
