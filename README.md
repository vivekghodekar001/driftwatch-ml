# driftwatch-ml

**Detect ML data drift with PSI + Kolmogorov–Smirnov statistics behind a small FastAPI service.**

## Features
- Population Stability Index (PSI) with quantile binning, implemented in NumPy
- Two-sample KS statistic without a SciPy dependency
- Configurable drift thresholds and a structured JSON drift report
- FastAPI endpoints: `GET /health`, `POST /drift`
- Deterministic synthetic demo with stable and shifted windows

## Architecture
```text
reference sample ─┐
                  ├─► PSI (quantile bins) ─┐
current sample ───┘                        ├─► drift report (JSON)
                  └─► KS statistic ────────┘        ▲
FastAPI /drift ─────────────────────────────────────┘
```

## Quickstart
```bash
git clone <this-repo-url>
cd driftwatch-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```
Run the API:
```bash
PYTHONPATH=src uvicorn driftwatch.app:app --port 8000
curl -X POST localhost:8000/drift -H 'Content-Type: application/json' \
  -d '{"reference": [0.1, 0.2, 0.3], "current": [2.1, 2.2, 2.3]}'
```

## API
| Endpoint | Description |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` |
| `POST /drift` | Body: `reference` and `current` number arrays; returns PSI, KS statistic, thresholds, and `drift_detected` |

## Results (measured)
Synthetic demo, 1,000 reference points (seed 42). Reproduce with `scripts/run_demo.py`.

| Window | PSI | KS statistic | Drift detected |
|---|---:|---:|---|
| Stable (mean 0.05) | 0.0177 | 0.028 | No |
| Shifted (mean 1.2, sd 1.3) | 1.0986 | 0.452 | Yes |

Tests: 4 passed.

## Limitations
- Univariate drift only; no multivariate or categorical drift yet
- KS is reported as a D statistic with a fixed threshold, not a p-value
- Demo data is synthetic; thresholds should be tuned per feature in production

## Roadmap
- Per-feature batch reports and categorical PSI
- KS p-values and alerting hooks (webhook/Slack)
- Reference-window versioning

## Tech stack
Python, NumPy, FastAPI, Uvicorn, pytest. MIT license.
