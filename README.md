<p align="center"><img src="assets/banner.png" alt="driftwatch-ml banner" width="100%"></p>

<h1 align="center">driftwatch-ml</h1>

<p align="center"><strong>Catch data drift before it breaks your model.</strong></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/driftwatch-ml/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://driftwatch-ml.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://driftwatch-ml.vercel.app">https://driftwatch-ml.vercel.app</a></p>

driftwatch-ml monitors feature distributions with Population Stability Index (PSI) and the Kolmogorov–Smirnov statistic, served through a FastAPI API. It is validated on real UCI Air Quality sensor readings: an early reference window is compared with a late current window, and genuine seasonal drift in NOx/NO2/temperature is detected while CO and humidity stay stable.

## Dataset

**UCI Air Quality** — Real hourly sensor readings from an Italian city (Mar 2004–Apr 2005); -200 codes treated as missing. Source: https://archive.ics.uci.edu/dataset/360/air+quality

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| CO(GT) PSI / KS | 0.0489 / 0.104 |
| NOx(GT) PSI / KS | 1.2086 / 0.4507 |
| NO2(GT) PSI / KS | 1.0759 / 0.4407 |
| T PSI / KS | 1.0794 / 0.4347 |
| RH PSI / KS | 0.0803 / 0.1 |
| Drift detected (NOx, NO2, T) | yes (PSI > 0.2) |

## Features

- PSI + KS drift detection with configurable thresholds
- FastAPI `/drift` endpoint for any two numeric samples
- Real-data validation on UCI Air Quality windows
- Interactive web console with per-feature drift timeline

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/driftwatch-ml.git
cd driftwatch-ml
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Limitations

Univariate drift only; multivariate shift and concept drift need labels. Thresholds (0.2) are conventional defaults, not tuned per feature.

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
