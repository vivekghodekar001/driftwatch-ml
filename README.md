<table align="center"><tr><td><img src="assets/logo.webp" alt="driftwatch-ml logo" width="96"></td><td>

# driftwatch-ml

**Catch data drift before it breaks your model.**

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="driftwatch-ml banner" width="100%"></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/driftwatch-ml/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://driftwatch-ml.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://driftwatch-ml.vercel.app">https://driftwatch-ml.vercel.app</a></p>

## Overview

A drift-monitoring service that compares reference and current feature distributions with Population Stability Index (PSI) and the Kolmogorov–Smirnov statistic. It is validated on real UCI Air Quality sensor windows and can also check live Open-Meteo air-quality data in the browser.

## Highlights

- PSI + KS detection with configurable thresholds
- FastAPI service (`POST /drift`, `GET /health`)
- Live Open-Meteo mode: 30 days of hourly NO2/PM2.5/CO for selectable cities
- Per-feature drift table with stable/DRIFT verdicts
- Input-first: paste your own reference/current samples and set PSI/KS thresholds

## Architecture

```mermaid
flowchart LR
  A[Reference window] --> C[PSI + KS engine]
  B[Current window] --> C
  C --> D{Drift?}
  D -->|yes| E[Alert + feature report]
  D -->|no| F[Stable verdict]
  G[Open-Meteo live API] --> B
```

## Dataset

| Field | Value |
| --- | --- |
| Name | UCI Air Quality |
| Source | https://archive.ics.uci.edu/dataset/360/air+quality |
| Size | 9471 |
| Notes | Real hourly sensor readings from an Italian city (Mar 2004–Apr 2005); -200 codes treated as missing. |

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Carbon monoxide PSI / KS | 0.0489 / 0.104 |
| Nitrogen oxides PSI / KS | 1.2086 / 0.4507 |
| Nitrogen dioxide PSI / KS | 1.0759 / 0.4407 |
| Temperature PSI / KS | 1.0794 / 0.4347 |
| Relative humidity PSI / KS | 0.0803 / 0.1 |

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/driftwatch-ml.git
cd driftwatch-ml
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage

```bash
curl -X POST https://driftwatch-ml.vercel.app/drift \
  -H 'Content-Type: application/json' \
  -d '{"reference":[1,2,3,4,5,6,7,8,9,10],"current":[8,9,10,11,12,13,14,15,16,17]}'
```

## Project structure

```text
driftwatch-ml/
├── src/driftwatch/        # core logic (dataset loaders, models, evaluation)
├── scripts/run_demo.py    # end-to-end demo on the real dataset
├── tests/test_core.py     # offline unit tests (no network)
├── index.html             # live interactive demo
├── assets/                # logo + banner
└── Dockerfile             # containerized run
```

## Design

The live demo uses a **Liquid glass + bento grid observability console** interface: a compact tabbed app shell (tool first, results and methods one tap away) so the working tool fits the viewport with minimal scrolling.

## Limitations

Univariate drift only; multivariate and concept drift need labels. Thresholds are conventional defaults, not tuned per feature.

## Roadmap

- Expand automated tests around edge cases
- Add dataset versioning notes when upstream data changes
- Benchmark against one additional baseline

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
