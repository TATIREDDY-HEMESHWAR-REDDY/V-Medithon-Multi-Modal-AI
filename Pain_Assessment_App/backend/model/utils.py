import os
import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT_NAME = "PainAssessment"

def set_uri():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))

def get_or_create_experiment() -> str:
    set_uri()
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if exp is None:
        exp_id = mlflow.create_experiment(EXPERIMENT_NAME)
    else:
        exp_id = exp.experiment_id
    return exp_id

def get_client() -> MlflowClient:
    set_uri()
    return MlflowClient()

def ensure_dirs():
    os.makedirs("backend/artifacts", exist_ok=True)
    os.makedirs("mlruns", exist_ok=True)
