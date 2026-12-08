import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from driftwatch.app import app  # noqa: F401  (Vercel ASGI entry)
