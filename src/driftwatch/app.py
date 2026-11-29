from fastapi import FastAPI
from pydantic import BaseModel
from driftwatch.core import drift_report

app = FastAPI(title="driftwatch-ml")

class DriftRequest(BaseModel):
    reference: list[float]
    current: list[float]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/drift")
def drift(req: DriftRequest):
    return drift_report(req.reference, req.current)
