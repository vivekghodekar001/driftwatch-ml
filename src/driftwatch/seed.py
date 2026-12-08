"""Seeded demo projects.

Provenance (also shown in UI/README):
- Air Quality Sensor Monitor: REAL UCI Air Quality rows bundled in
  data/air_quality.csv (reference = first window, currents = later windows).
- Fraud / Churn / Credit: clearly-labelled SYNTHETIC data generated with a
  fixed seed; every metric is then measured by running the real engine on
  that data. No number in the dashboard is hand-written.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from driftwatch.analysis import analyze_run
from driftwatch.performance import classification_performance
from driftwatch.store import Alert, Dataset, Project, Run, session

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _rows(cols: dict) -> list[dict]:
    keys = list(cols)
    return [
        {
            k: (float(cols[k][i]) if isinstance(cols[k][i], (np.floating, np.integer)) else cols[k][i])
            for k in keys
        }
        for i in range(len(cols[keys[0]]))
    ]


def _fraud(rng, n, drift: float):
    amount = rng.lognormal(5.2 + 0.55 * drift, 0.9, n)
    _hp = np.array([3, 2, 1, 1, 1, 2, 4, 6, 7, 7, 7, 7, 8, 7, 7, 7, 6, 6, 7, 8, 7, 6, 5, 4], dtype=float)
    hour = rng.choice(24, n, p=_hp / _hp.sum())
    merchant = rng.choice(
        ["grocery", "electronics", "travel", "food", "fashion", "crypto"],
        n,
        p=[0.30 - 0.08 * drift, 0.18 + 0.04 * drift, 0.10, 0.20, 0.15, 0.07 + 0.04 * drift],
    )
    payment = rng.choice(
        ["card", "upi", "netbanking", "wallet"],
        n,
        p=[0.45 - 0.20 * drift, 0.30 + 0.22 * drift, 0.15, 0.10 - 0.02 * drift],
    )
    city = rng.choice(["metro", "tier2", "tier3"], n, p=[0.5 + 0.12 * drift, 0.32, 0.18 - 0.12 * drift])
    device_age = rng.gamma(2.0, 180 * (1 - 0.35 * drift), n)
    account_age = rng.gamma(3.0, 300, n)
    velocity = rng.poisson(2 + 2.5 * drift, n)
    merchant_risk = np.clip(rng.beta(2, 5, n) + 0.18 * drift, 0, 1)
    weekend = rng.binomial(1, 0.28 + 0.1 * drift, n)
    # Fixed production model scores from the reference relationship; the true
    # label relationship degrades under drift (unobserved shift + noise), so
    # delayed-label F1 genuinely falls as severity rises.
    base = (
        -3.8
        + 0.35 * np.log(amount)
        + 2.2 * merchant_risk
        + 0.25 * velocity
        + np.where(merchant == "crypto", 0.9, 0)
        - 0.001 * device_age
    )
    label_logit = base - 2.4 * drift + rng.normal(0, 0.35 + 1.8 * drift, n)
    label = (rng.random(n) < 1 / (1 + np.exp(-label_logit))).astype(int)
    score = 1 / (1 + np.exp(-(base + rng.normal(0, 0.3, n))))
    pred = (score > 0.35).astype(int)
    return _rows(
        {
            "transaction_amount": np.round(amount, 2),
            "hour_of_day": hour,
            "merchant_category": merchant,
            "payment_method": payment,
            "city_tier": city,
            "device_age_days": np.round(device_age),
            "account_age_days": np.round(account_age),
            "velocity_1h": velocity,
            "merchant_risk_score": np.round(merchant_risk, 3),
            "is_weekend": weekend,
            "prediction": pred,
            "prediction_score": np.round(score, 4),
            "label": label,
        }
    )


def _churn(rng, n, drift: float):
    tenure = rng.gamma(2.5, 14, n)
    charges = rng.normal(65 + 22 * drift, 18, n)
    tickets = rng.poisson(1.2 + 1.6 * drift, n)
    contract = rng.choice(
        ["month_to_month", "one_year", "two_year"], n, p=[0.45 + 0.2 * drift, 0.3, 0.25 - 0.2 * drift]
    )
    channel = rng.choice(["online", "store", "partner"], n, p=[0.5 + 0.15 * drift, 0.3, 0.2 - 0.15 * drift])
    usage = rng.gamma(3, 40 * (1 - 0.25 * drift), n)
    base = (
        -1.7
        - 0.03 * tenure
        + 0.02 * charges
        + 0.35 * tickets
        + np.where(contract == "month_to_month", 0.8, 0)
    )
    label_logit = base - 1.8 * drift + rng.normal(0, 0.4 + 1.8 * drift, n)
    label = (rng.random(n) < 1 / (1 + np.exp(-label_logit))).astype(int)
    score = 1 / (1 + np.exp(-(base + rng.normal(0, 0.35, n))))
    return _rows(
        {
            "tenure_months": np.round(tenure, 1),
            "monthly_charges": np.round(charges, 2),
            "support_tickets": tickets,
            "contract_type": contract,
            "signup_channel": channel,
            "usage_gb": np.round(usage, 1),
            "prediction": (score > 0.4).astype(int),
            "prediction_score": np.round(score, 4),
            "label": label,
        }
    )


def _credit(rng, n, drift: float):
    income = rng.lognormal(10.6 - 0.25 * drift, 0.55, n)
    loan = rng.lognormal(9.8 + 0.4 * drift, 0.7, n)
    credit_score = np.clip(rng.normal(690 - 55 * drift, 60, n), 300, 850)
    employment = rng.gamma(2.2, 3.2, n)
    purpose = rng.choice(
        ["home", "auto", "personal", "business"],
        n,
        p=[0.35 - 0.1 * drift, 0.25, 0.25 + 0.12 * drift, 0.15 - 0.02 * drift],
    )
    region = rng.choice(["north", "south", "east", "west"], n)
    base = 0.1 - 0.008 * (credit_score - 650) + 0.5 * np.log(loan / income)
    label_logit = base - 1.8 * drift + rng.normal(0, 0.4 + 1.8 * drift, n)
    label = (rng.random(n) < 1 / (1 + np.exp(-label_logit))).astype(int)
    score = 1 / (1 + np.exp(-(base + rng.normal(0, 0.35, n))))
    return _rows(
        {
            "annual_income": np.round(income),
            "loan_amount": np.round(loan),
            "credit_score": np.round(credit_score),
            "employment_years": np.round(employment, 1),
            "loan_purpose": purpose,
            "region": region,
            "prediction": (score > 0.4).astype(int),
            "prediction_score": np.round(score, 4),
            "label": label,
        }
    )


def _air_quality():
    path = DATA_DIR / "air_quality.csv"
    with open(path, newline="") as f:
        raw = list(csv.DictReader(f))

    def conv(r):
        out = {}
        for k, v in r.items():
            if k == "month":
                out[k] = v
            else:
                out[k] = float(v) if v not in ("", None) else None
        return out

    rows = [conv(r) for r in raw]
    reference, rest = rows[:1500], rows[1500:]
    windows = [rest[i * 700 : (i + 1) * 700] for i in range(6)]
    return reference, windows


PROJECTS = [
    {
        "name": "Fraud Detection Monitor",
        "problem_type": "classification",
        "description": "Card/UPI fraud model — festive-season drift storyline.",
        "provenance": "Synthetic demo data (fixed seed), metrics measured by the engine.",
        "config": {
            "feature_columns": [
                "transaction_amount",
                "hour_of_day",
                "merchant_category",
                "device_age_days",
                "account_age_days",
                "velocity_1h",
                "merchant_risk_score",
                "is_weekend",
                "city_tier",
            ],
            "importances": {
                "transaction_amount": 0.24,
                "merchant_risk_score": 0.21,
                "velocity_1h": 0.16,
                "device_age_days": 0.12,
                "merchant_category": 0.10,
                "hour_of_day": 0.07,
                "account_age_days": 0.05,
                "city_tier": 0.03,
                "is_weekend": 0.02,
            },
            "prediction_column": "prediction",
            "score_column": "prediction_score",
            "label_column": "label",
            "segment_column": "payment_method",
            "problem_type": "classification",
        },
        "gen": _fraud,
        "drifts": [0.05, 0.2, 0.4, 0.65, 0.9, 1.15],
    },
    {
        "name": "Air Quality Sensor Monitor",
        "problem_type": "classification",
        "description": "UCI Air Quality sensors — early reference window vs later production windows.",
        "provenance": "Real UCI Air Quality dataset rows (archive.ics.uci.edu/dataset/360).",
        "config": {
            "feature_columns": ["co", "nox", "no2", "temperature", "humidity"],
            "importances": {"nox": 0.3, "no2": 0.3, "co": 0.2, "temperature": 0.1, "humidity": 0.1},
            "segment_column": "month",
            "problem_type": "classification",
        },
        "gen": None,
        "drifts": [0] * 6,
    },
    {
        "name": "E-commerce Churn Monitor",
        "problem_type": "classification",
        "description": "Subscription churn model after a pricing change.",
        "provenance": "Synthetic demo data (fixed seed), metrics measured by the engine.",
        "config": {
            "feature_columns": [
                "tenure_months",
                "monthly_charges",
                "support_tickets",
                "contract_type",
                "usage_gb",
            ],
            "importances": {
                "contract_type": 0.3,
                "tenure_months": 0.25,
                "monthly_charges": 0.2,
                "support_tickets": 0.15,
                "usage_gb": 0.1,
            },
            "prediction_column": "prediction",
            "score_column": "prediction_score",
            "label_column": "label",
            "segment_column": "signup_channel",
            "problem_type": "classification",
        },
        "gen": _churn,
        "drifts": [0.0, 0.15, 0.35, 0.55, 0.8, 1.0],
    },
    {
        "name": "Credit Risk Monitor",
        "problem_type": "classification",
        "description": "Loan default model after a policy change widened approvals.",
        "provenance": "Synthetic demo data (fixed seed), metrics measured by the engine.",
        "config": {
            "feature_columns": [
                "annual_income",
                "loan_amount",
                "credit_score",
                "employment_years",
                "loan_purpose",
            ],
            "importances": {
                "credit_score": 0.35,
                "loan_amount": 0.25,
                "annual_income": 0.2,
                "employment_years": 0.1,
                "loan_purpose": 0.1,
            },
            "prediction_column": "prediction",
            "score_column": "prediction_score",
            "label_column": "label",
            "segment_column": "region",
            "problem_type": "classification",
        },
        "gen": _credit,
        "drifts": [0.0, 0.1, 0.3, 0.5, 0.75, 0.95],
    },
]


def _save_dataset(db, project_id, name, kind, rows):
    ds = Dataset(
        project_id=project_id,
        name=name,
        kind=kind,
        row_count=len(rows),
        columns_json=json.dumps(list(rows[0]) if rows else []),
        rows_json=json.dumps(rows),
    )
    db.add(ds)
    db.flush()
    return ds


def seed_demo_data(force: bool = False) -> int:
    db = session()
    try:
        if db.query(Project).count() and not force:
            return 0
        created = 0
        for spec in PROJECTS:
            rng = np.random.default_rng(sum(spec["name"].encode()) * 7919 % 100000)
            project = Project(
                name=spec["name"],
                problem_type=spec["problem_type"],
                description=spec["description"],
                provenance=spec["provenance"],
                config_json=json.dumps(spec["config"]),
            )
            db.add(project)
            db.flush()
            if spec["gen"] is None:
                reference, windows = _air_quality()
            else:
                reference = spec["gen"](rng, 3000, 0.0)
                windows = [spec["gen"](rng, 1000, d) for d in spec["drifts"]]
            ref_ds = _save_dataset(db, project.id, "reference window", "reference", reference)
            baseline = None
            if spec["config"].get("label_column"):
                baseline = classification_performance(
                    [r["label"] for r in reference],
                    [r["prediction"] for r in reference],
                    [r["prediction_score"] for r in reference],
                )
            prior: list[float] = []
            for i, window in enumerate(windows):
                cur_ds = _save_dataset(db, project.id, f"production window {i + 1}", "current", window)
                report = analyze_run(
                    reference, window, spec["config"], baseline_performance=baseline, prior_severities=prior
                )
                prior.append(report["severity"])
                run = Run(
                    project_id=project.id,
                    reference_dataset_id=ref_ds.id,
                    current_dataset_id=cur_ds.id,
                    trigger="scheduled",
                    severity=report["severity"],
                    band=report["band"],
                    report_json=json.dumps(report),
                    created_at=datetime.now(timezone.utc) - timedelta(days=(len(windows) - i) * 7),
                )
                db.add(run)
                db.flush()
                if report["severity"] > 30:
                    sev = "critical" if report["severity"] > 80 else "warning"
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
                                f"Top drivers: {top}. "
                                f"{report['recommendations'][0]['message']}"
                            ),
                            status="resolved" if i < len(windows) - 2 else "open",
                            created_at=run.created_at,
                        )
                    )
                created += 1
        db.commit()
        return created
    finally:
        db.close()
