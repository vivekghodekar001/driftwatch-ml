<table align="center"><tr><td><img src="assets/logo.webp" alt="DriftWatch-ML logo" width="96"></td><td>

# DriftWatch-ML

**Production-style ML observability platform** monitoring data drift, prediction drift and delayed-label performance degradation for tabular models, with scheduled runs, alerting and explainable root-cause analysis.

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="DriftWatch-ML banner" width="100%"></p>

[![CI](https://github.com/vivekghodekar001/driftwatch-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/vivekghodekar001/driftwatch-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-teal)
![Tests](https://img.shields.io/badge/tests-31%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** https://driftwatch-ml.vercel.app · **API docs:** https://driftwatch-ml.vercel.app/docs · **Interview guide:** [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

## Try it in 60 seconds

1. Open the live demo — four seeded monitored models load with real run history.
2. Click **Fraud Detection Monitor**, step through windows 1→6: severity climbs 5.5 → 56.2 as 7/9 features drift.
3. Read the recommendation, root-cause ranking, segment table and alert inbox.
4. Upload your own reference + current CSVs under *Monitor your own model* — results compute live from your data.

## Why this exists

Models are trained on past data. When production data changes — a festival sale, a new payment method, a policy change — predictions quietly become unreliable. DriftWatch answers the questions an ML team actually asks:

1. Did live data move away from training data? Which features, how much?
2. Did prediction behaviour change?
3. Is performance dropping now that delayed labels arrived?
4. Which segment is causing it?
5. Retrain, fix the pipeline, or just watch?

## Features

- **Project/model registry** with schema, feature importances, segment/prediction/label column config
- **CSV ingestion** (JSON or multipart upload) with schema validation and structured errors
- **Type-aware drift engine** (own implementation): numeric KS + PSI + normalized Wasserstein, categorical Jensen–Shannon + chi-square, binary proportion z-test, low-cardinality handling
- **Data-quality checks**: missing/extra columns, type mismatch, missing-rate spikes, constant columns, duplicates, small samples
- **Drift severity score 0–100** (Stable / Watch / Investigate / Critical) + honest **confidence score**
- **Root-cause ranking**: drift × importance × data-quality penalty × segment lift (fallback importance labelled)
- **Recommendation engine**: retrain candidate, watch persistence, schema fix, serving check, segment investigation — each with evidence
- **Prediction drift** and **delayed-label performance** (accuracy/precision/recall/F1/AUC/confusion; MAE/RMSE/R² for regression), with label backfill endpoint
- **Segment analysis**, monitoring **run history**, **alert inbox** with open → acknowledged → resolved lifecycle, Slack-style **webhook simulation**
- **JSON/CSV export**, scheduled-run simulation endpoint, optional **API-key auth** for `/api/v1`
- Legacy stateless `POST /drift` and `GET /health` kept working; plus `/ready`, `/version`

## Architecture

```mermaid
flowchart LR
    U[User / Data Scientist] --> FE[Dashboard<br/>served by FastAPI]
    FE --> API[FastAPI API<br/>/api/v1]
    API --> DB[(SQLite local /<br/>Postgres via DATABASE_URL)]
    API --> E[Drift Engine<br/>type-aware tests]
    E --> S[Severity + Root Cause<br/>+ Recommendations]
    S --> DB
    API --> A[Alerts + Webhook<br/>simulation]
    API --> EX[JSON / CSV Export]
```

Single-service deploy (dashboard + API in one FastAPI app) keeps the public demo reliable on Vercel serverless; `docker-compose.yml` runs the full local stack with Postgres. Storage is SQLAlchemy, so `DATABASE_URL` switches SQLite ↔ Postgres with no code change.

## Methodology

| Feature type | Methods | Drift rule |
|---|---|---|
| Numeric | KS, PSI, Wasserstein (normalized by reference IQR) | PSI > 0.2 or KS > 0.2 or W/IQR > 0.5 |
| Categorical / low-cardinality | Jensen–Shannon distance, chi-square | JS > 0.1 and p < 0.05 |
| Binary | Proportion z-test | \|Δrate\| > 5pp and p < 0.05 |

- **Dataset drift**: importance-weighted share of drifted features ≥ 30%.
- **Severity** = 100 × (0.35·weighted feature drift + 0.25·prediction drift + 0.25·performance drop + 0.15·data-quality issues), dampened by confidence.
- **Confidence** = sample-size factor (rows/500, capped) × schema quality × method quality. Small samples lower confidence instead of overclaiming.
- **Performance drop** is measured against the reference-window baseline (F1 for classification, RMSE for regression).

## Demo data & measured validation

Seeded on first start by actually running the engine — no hand-written numbers. Provenance is shown in the UI:

| Project | Data | Severity windows 1→6 | Latest finding |
|---|---|---|---|
| Fraud Detection Monitor | Synthetic, fixed seed (labelled) | 5.5 → 21.3 → 38.1 → 43.4 → 47.1 → **56.2** | 7/9 features drifted; drivers transaction_amount, merchant_risk_score, velocity_1h; retrain candidate |
| Air Quality Sensor Monitor | **Real UCI Air Quality rows** bundled in `data/air_quality.csv` | 20.1 → 35.3 → 25.2 → 29.8 → 31.6 → 25.1 | NOx/NO2 genuinely drift in late windows; CO/humidity stable |
| E-commerce Churn Monitor | Synthetic, fixed seed (labelled) | 6.5 → 10.1 → 26.5 → 39.0 → 41.3 → **45.5** | 4/5 drifted; monthly_charges top driver |
| Credit Risk Monitor | Synthetic, fixed seed (labelled) | 16.6 → 6.3 → 30.5 → 45.1 → 56.8 → **62.6** | Investigate band; credit_score top driver |

One full monitoring run (9 features, 3,000 reference + 1,000 current rows, segments included) takes ~0.3 s locally. Changing the uploaded current CSV changes severity, drivers and recommendations — covered by an automated test.

## API examples

```bash
# legacy stateless check
curl -X POST https://driftwatch-ml.vercel.app/drift \
  -H 'Content-Type: application/json' \
  -d '{"reference":[1,2,3,4,5,6,7,8,9,10,11,12],"current":[40,41,42,43,44,45,46,47,48,49,50,51]}'

# platform flow
curl -X POST localhost:8000/api/v1/projects -H 'Content-Type: application/json' \
  -d '{"name":"Fraud model","config":{"prediction_column":"prediction","label_column":"label","segment_column":"channel"}}'
curl -X POST localhost:8000/api/v1/projects/<id>/datasets -H 'Content-Type: application/json' \
  -d '{"name":"ref.csv","kind":"reference","csv_text":"amount,channel,prediction,label\n..."}'
curl -X POST localhost:8000/api/v1/projects/<id>/runs -d '{}' -H 'Content-Type: application/json'
curl localhost:8000/api/v1/runs/<run_id>/export.json
curl -X POST localhost:8000/api/v1/runs/<run_id>/labels \
  -d '{"csv_text":"label\n1\n0\n..."}' -H 'Content-Type: application/json'   # delayed labels
```

Set `DRIFTWATCH_API_KEY` to require an `X-API-Key` header on `/api/v1`.

## Run locally

```bash
pip install -r requirements.txt
PYTHONPATH=src uvicorn driftwatch.app:app --port 8000   # dashboard at localhost:8000

# or full stack with Postgres
docker compose up --build                               # app :8000, Postgres :5432
```

## Testing & quality

```bash
pip install -r requirements-dev.txt
ruff check src tests scripts
python -m pytest -q        # 31 tests: algorithms, severity, recommendations,
                           # confidence, API flow, schema mismatch, delayed
                           # labels, alert lifecycle, auth, changed-input
```

CI runs lint + tests and a Docker build with health checks on every push/PR.

## Limitations (honest)

- Drift is a statistical signal, not proof of model failure — a feature can drift without harming performance, and performance can drop without obvious feature drift. That is why prediction drift and delayed-label performance are tracked alongside.
- Univariate tests only; no multivariate/domain-classifier drift yet (roadmap).
- Public demo storage is ephemeral (serverless `/tmp` SQLite, reseeded per cold start); use Postgres via `DATABASE_URL` for durable history.
- Webhook delivery is simulated (payload returned, nothing sent) to avoid an SSRF surface in the public demo.
- Fraud/churn/credit demo data is synthetic and labelled as such; only the Air Quality project uses real data.

## Roadmap

Multivariate drift (domain classifier), estimated performance without labels, real Slack/email delivery, Alembic migrations, per-feature history charts, LLM-output monitoring.

## Resume bullets

- Built DriftWatch-ML, a production-style ML observability platform (FastAPI, SQLAlchemy, Docker, CI) monitoring data drift, prediction drift and delayed-label performance degradation for tabular models, with a live dashboard and 4 seeded monitored models.
- Implemented a type-aware drift engine from scratch (KS, PSI, Wasserstein, Jensen–Shannon, chi-square, proportion tests) with severity scoring, confidence estimation, root-cause ranking and an evidence-backed recommendation engine.
- Designed the end-to-end monitoring workflow: CSV ingestion with schema validation, persistent run history, segment analysis, alert lifecycle, JSON/CSV export and API-key auth; 31 automated tests including changed-input and delayed-label backfill flows.
- Validated on real UCI Air Quality sensor windows (NOx/NO2 drift detected, CO/humidity stable) and measured ~0.3 s per full monitoring run.
