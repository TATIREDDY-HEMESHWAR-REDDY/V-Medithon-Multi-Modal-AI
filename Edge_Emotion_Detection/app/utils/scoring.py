import numpy as np
from typing import Dict, List

def compute_scalar_score(probs: Dict[str, float], weights: List[float]) -> float:
    # Order must match labels: ["neutral","happiness","surprise","sadness","anger","disgust","fear","contempt"]
    vec = np.array([probs.get(k, 0.0) for k in ["neutral","happiness","surprise","sadness","anger","disgust","fear","contempt"]], dtype=np.float32)
    w = np.array(weights, dtype=np.float32)
    # Weighted sum then scale to 0..10
    raw = float(np.dot(vec, w) / max(1e-6, w.sum()))
    score = max(0.0, min(10.0, raw * 10.0))
    return score

class EMASmoother:
    def __init__(self, alpha=0.15):
        self.alpha = alpha
        self.state = None

    def step(self, value: float) -> float:
        if self.state is None:
            self.state = value
        else:
            self.state = self.alpha * value + (1 - self.alpha) * self.state
        return float(self.state)
