import numpy as np
from .config import FEATURES
def fuse(features: dict):
    row = [features.get(k, 0.0) for k in FEATURES]
    return np.array(row, dtype=float).reshape(1, -1)
