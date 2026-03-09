import os
from dotenv import load_dotenv
load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
DATA_PATH = os.getenv("DATA_PATH", "data/pain_assessment_dataset.csv")
PREDICTION_INTERVAL_SEC = float(os.getenv("PREDICTION_INTERVAL_SEC", 2))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))

FEATURES = [
    "HeartRate","HRV","SystolicBP","DiastolicBP","SpO2","PulseRate",
    "SkinTemp","EDA","RespiratoryRate","FacialExpressionScore","VocalStress",
    "MovementIntensity","PostureScore","EMGActivity","SleepQuality",
    "MedicationIntake","SelfReportedScore",
]

TARGET_CLASS = "Pain_Level"
TARGET_REG = "Pain_Score"
