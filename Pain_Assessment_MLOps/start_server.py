import os, threading, subprocess, time, mlflow
from fastapi import FastAPI
import uvicorn
from src.config import MLFLOW_TRACKING_URI, DATA_PATH
from src.iot_manager import IoTManager
from src.predict_loop import run_prediction_loop
from src.utils import log_params_dict

app = FastAPI(title="Cancer Pain Assessment – Automated Pipeline")
manager = IoTManager()
stop_event = threading.Event()
pred_thread = None

def artifacts_exist():
    return all(os.path.exists(p) for p in [
        "artifacts/model_clf.joblib", "artifacts/model_reg.joblib", "artifacts/scaler.joblib"
    ])

@app.on_event("startup")
def startup_event():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if not artifacts_exist():
        subprocess.check_call(["python", "-m", "src.train", "--data_path", DATA_PATH])
    manager.start()
    global pred_thread
    pred_thread = threading.Thread(
        target=run_prediction_loop, args=(manager.latest_values, log_params_dict, stop_event), daemon=True
    )
    pred_thread.start()

@app.on_event("shutdown")
def shutdown_event():
    stop_event.set()
    if pred_thread is not None:
        pred_thread.join(timeout=2)
    manager.stop()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/latest")
def latest():
    return manager.latest_values()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
