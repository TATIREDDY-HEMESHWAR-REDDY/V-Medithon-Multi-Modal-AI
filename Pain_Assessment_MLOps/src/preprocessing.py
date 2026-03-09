import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .config import FEATURES, TARGET_CLASS, TARGET_REG

# Mapping: dataset column -> project feature name (fills based on user's CSV header)
COLUMN_MAPPING = {
    "Heart_Rate_bpm": "HeartRate",
    "HRV": "HRV",
    "Respiratory_Rate": "RespiratoryRate",
    "Systolic_BP": "SystolicBP",
    "Diastolic_BP": "DiastolicBP",
    "Skin_Temperature": "SkinTemp",
    "SpO2": "SpO2",
    "EDA_GSR": "EDA",
    "Facial_Expression_Score": "FacialExpressionScore",
    "Vocal_Tone_Stress": "VocalStress",
    "Body_Movement": "MovementIntensity",
    "Muscle_Tension": "EMGActivity",
    "Sleep_Quality": "SleepQuality",
    "Medication_Intake": "MedicationIntake",
    "Patient_Reported_Score": "SelfReportedScore",
    "Pain_Score": "Pain_Score",
    "Pain_Level": "Pain_Level",
}

def apply_mapping(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_MAPPING)
    # Ensure required feature columns exist; create with defaults if missing
    for feat in FEATURES:
        if feat not in df.columns:
            if feat == "MedicationIntake":
                df[feat] = 0
            else:
                df[feat] = 0.0
    # Ensure targets exist
    if TARGET_CLASS not in df.columns or TARGET_REG not in df.columns:
        raise ValueError(f"Target columns missing after mapping: expected {TARGET_CLASS} and {TARGET_REG}. Found: {df.columns.tolist()}")
    return df

def split_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    df = apply_mapping(df)
    # Convert numeric columns safely
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = df[FEATURES].copy()
    y_class = pd.to_numeric(df[TARGET_CLASS], errors="coerce").fillna(0).astype(int).copy()
    y_reg = pd.to_numeric(df[TARGET_REG], errors="coerce").fillna(0.0).copy()

    # If stratify would fail (too few samples in a class), fall back without stratify
    stratify = y_class if y_class.nunique() > 1 and min(y_class.value_counts()) > 1 else None

    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg, test_size=test_size, random_state=random_state, stratify=stratify
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    return (X_train_s, X_test_s, y_class_train, y_class_test, y_reg_train, y_reg_test, scaler)
