import json, sys
import numpy as np
sys.path.insert(0, "src")
from driftwatch.core import drift_report

rng = np.random.default_rng(42)
reference = rng.normal(0.0, 1.0, 1000)          # synthetic reference window
stable = rng.normal(0.05, 1.0, 1000)            # synthetic stable window
shifted = rng.normal(1.2, 1.3, 1000)            # synthetic drifted window
print(json.dumps({"stable_window": drift_report(reference, stable),
                  "shifted_window": drift_report(reference, shifted)}, indent=2))
