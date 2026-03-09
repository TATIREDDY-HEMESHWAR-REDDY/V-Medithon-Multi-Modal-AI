import time, mlflow, pandas as pd
from joblib import load
from .config import MLFLOW_TRACKING_URI, PREDICTION_INTERVAL_SEC
from .feature_fusion import fuse
class Predictor:
    def __init__(self):
        self.clf = load("artifacts/model_clf.joblib")
        self.reg = load("artifacts/model_reg.joblib")
        self.scaler = load("artifacts/scaler.joblib")
    def predict_one(self, fused_row):
        Xs = self.scaler.transform(fused_row)
        try:
            y_class = int(self.clf.predict(Xs)[0])
            proba = self.clf.predict_proba(Xs)[0].tolist()
        except Exception:
            y_class = int(self.clf.predict(Xs)[0])
            proba = []
        y_reg = float(self.reg.predict(Xs)[0])
        return y_class, y_reg, proba
def run_prediction_loop(latest_values_fn, log_param_cb, stop_event):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_name="live_inference", nested=True):
        predictor = Predictor()
        while not stop_event.is_set():
            record = latest_values_fn()
            fused = fuse(record)
            y_class, y_reg, proba = predictor.predict_one(fused)
            log_param_cb(record)
            mlflow.log_metric("pred_Pain_Level", y_class)
            mlflow.log_metric("pred_Pain_Score", y_reg)
            time.sleep(PREDICTION_INTERVAL_SEC)