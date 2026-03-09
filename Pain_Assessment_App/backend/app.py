
import os, asyncio, json
from datetime import datetime, timezone
from typing import List, Dict, Any

import pandas as pd
import joblib
import mlflow
from mlflow.tracking import MlflowClient
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from model.train import train_if_needed, FEATURES
from model.utils import get_or_create_experiment, get_client, ensure_dirs

app = FastAPI(title="Pain Assessment API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = os.getenv("DATA_PATH", "data/pain_assessment_dataset.csv")
LIVE_INTERVAL_SEC = int(os.getenv("LIVE_INTERVAL_SEC", "10"))

# state
df: pd.DataFrame = None
cls_model = None
reg_model = None
live_run_id: str = None
clients: List[WebSocket] = []
row_index = 0
step = 0

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def load_dataset():
    global df
    df = pd.read_csv(DATA_PATH)

def load_models():
    global cls_model, reg_model
    cls_path, reg_path = train_if_needed()
    cls_model = joblib.load(cls_path)
    reg_model = joblib.load(reg_path)

def start_live_run():
    global live_run_id
    exp_id = get_or_create_experiment()
    client = MlflowClient()
    run = client.create_run(experiment_id=exp_id, tags={"run_type":"live_inference"}, run_name=f"live-{datetime.utcnow().isoformat()}")
    client.log_param(run.info.run_id, "source", "simulated_iot")
    live_run_id = run.info.run_id

def build_devices_row(row) -> Dict[str, Any]:
    from simulator.devices import ecg_hr_monitor, bp_monitor, pulse_oximeter, skin_patch, resp_belt, face_camera, microphone, motion_imu, emg_patch, sleep_tracker, mobile_app_logs
    data = {}
    for mod in [ecg_hr_monitor, bp_monitor, pulse_oximeter, skin_patch, resp_belt, face_camera, microphone, motion_imu, emg_patch, sleep_tracker, mobile_app_logs]:
        data.update(mod.generate(row))
    return data

async def push_loop():
    global row_index, step, clients
    await asyncio.sleep(1.5)
    client = MlflowClient()
    while True:
        try:
            row = df.iloc[row_index]
            devices_data = build_devices_row(row)

            X = [[devices_data[f] for f in FEATURES]]
            pain_level_pred = int(cls_model.predict(X)[0])
            pain_score_pred = float(reg_model.predict(X)[0])

            payload = {
                "timestamp": now_iso(),
                "parameters": devices_data,
                "predictions": {"Pain_Level": pain_level_pred, "Pain_Score": round(pain_score_pred,3)},
                "step": step
            }

            # log metrics per step
            for k, v in {**{k: float(v) for k,v in devices_data.items()}, "pred_Pain_Score": float(pain_score_pred), "pred_Pain_Level": float(pain_level_pred), "tick": 1.0}.items():
                client.log_metric(live_run_id, k, float(v), step=step)
            client.log_param(live_run_id, f"ts_step_{step}", payload["timestamp"])

            # broadcast
            dead = []
            for ws in clients:
                try:
                    await ws.send_text(json.dumps(payload))
                except Exception:
                    dead.append(ws)
            for d in dead:
                if d in clients:
                    clients.remove(d)

            step += 1
            row_index = (row_index + 1) % len(df)
            await asyncio.sleep(LIVE_INTERVAL_SEC)
        except Exception as e:
            print("push_loop error:", e, flush=True)
            await asyncio.sleep(LIVE_INTERVAL_SEC)

@app.on_event("startup")
async def startup_event():
    ensure_dirs()
    load_dataset()
    load_models()
    start_live_run()
    asyncio.create_task(push_loop())

@app.get("/health")
def health():
    return {"status":"ok","interval":LIVE_INTERVAL_SEC}

@app.websocket("/ws/live")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    clients.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        if ws in clients:
            clients.remove(ws)

def _serialize_run(run):
    info = run.info; data = run.data
    return {
        "run_id": info.run_id,
        "status": info.status,
        "start_time": info.start_time,
        "end_time": info.end_time,
        "metrics": data.metrics,
        "params": data.params,
        "tags": data.tags,
    }

@app.get("/runs")
def list_runs(limit: int = 100):
    client = get_client()
    exp = mlflow.get_experiment_by_name("PainAssessment")
    if not exp:
        return {"runs":[]}
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=limit)
    return {"runs":[_serialize_run(r) for r in runs]}

@app.get("/runs/{run_id}")
def run_detail(run_id: str):
    client = get_client()
    run = client.get_run(run_id)
    # Build per-step history from metrics
    # Find steps by 'tick' metric history
    try:
        ticks = client.get_metric_history(run_id, "tick")
        steps = [m.step for m in ticks]
    except Exception:
        steps = []

    keys = FEATURES + ["pred_Pain_Score","pred_Pain_Level"]
    histories = {k:{m.step:m.value for m in client.get_metric_history(run_id, k)} for k in keys if k}

    # collect timestamps from params
    params = run.data.params
    ts_by_step = {}
    for k,v in params.items():
        if k.startswith("ts_step_"):
            try:
                st = int(k.split("_")[-1])
                ts_by_step[st] = v
            except: pass

    step_rows = []
    for st in sorted(steps):
        row = {"step": st, "timestamp": ts_by_step.get(st)}
        params_at_step = {k: histories.get(k,{}).get(st) for k in FEATURES}
        preds_at_step = {
            "Pain_Level": histories.get("pred_Pain_Level",{}).get(st),
            "Pain_Score": histories.get("pred_Pain_Score",{}).get(st),
        }
        row["parameters"] = params_at_step
        row["predictions"] = preds_at_step
        step_rows.append(row)

    return {"run": _serialize_run(run), "history": step_rows}
