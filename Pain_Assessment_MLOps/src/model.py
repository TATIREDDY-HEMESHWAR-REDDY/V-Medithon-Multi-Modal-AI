from dataclasses import dataclass
from typing import Any
import numpy as np

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

@dataclass
class PainModels:
    clf: Any
    reg: Any
    scaler: Any

def build_models():
    if HAS_XGB:
        clf = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, objective="multi:softprob", num_class=4,
            reg_lambda=1.0, reg_alpha=0.0, tree_method="hist", random_state=42
        )
        reg = XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
            reg_lambda=1.0, reg_alpha=0.0, tree_method="hist", random_state=42
        )
    else:
        clf = GradientBoostingClassifier(random_state=42)
        reg = GradientBoostingRegressor(random_state=42)
    return clf, reg

def predict(models: PainModels, X: np.ndarray):
    y_class_proba = models.clf.predict_proba(X)[0]
    y_class = int(np.argmax(y_class_proba))
    y_reg = float(models.reg.predict(X)[0])
    return y_class, y_reg, y_class_proba.tolist()