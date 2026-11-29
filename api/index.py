import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from driftwatch.app import app

@app.get("/")
def root():
    return {"service": "driftwatch-ml", "description": "ML drift monitoring service: PSI and KS-test drift detection with a FastAPI API.",
            "docs": "/docs", "health": "/health"}
