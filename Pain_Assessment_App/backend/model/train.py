import os, joblib, mlflow, mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
import matplotlib.pyplot as plt
from xgboost import XGBClassifier, XGBRegressor
from .utils import get_or_create_experiment, ensure_dirs

DATA_PATH = os.getenv("DATA_PATH", "data/pain_assessment_dataset.csv")
CLS_MODEL_PATH = "backend/artifacts/xgb_pain_level.pkl"
REG_MODEL_PATH = "backend/artifacts/xgb_pain_score.pkl"

FEATURES = [
    'Heart_Rate_bpm','HRV','Respiratory_Rate','Systolic_BP','Diastolic_BP',
    'Skin_Temperature','SpO2','EDA_GSR','Facial_Expression_Score','Vocal_Tone_Stress',
    'Body_Movement','Muscle_Tension','Sleep_Quality','Medication_Intake','Patient_Reported_Score'
]
TARGET_CLS = 'Pain_Level'
TARGET_REG = 'Pain_Score'

def _plot_confusion(cm, labels):
    import numpy as np
    fig = plt.figure(figsize=(4,4))
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = range(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    thresh = cm.max() / 2.0 if cm.size else 0.5
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i,j]) if i < cm.shape[0] and j < cm.shape[1] else 0
            plt.text(j, i, str(val), ha='center', va='center',
                color='white' if val > thresh else 'black')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    return fig

def train_if_needed():
    ensure_dirs()
    if os.path.exists(CLS_MODEL_PATH) and os.path.exists(REG_MODEL_PATH):
        return CLS_MODEL_PATH, REG_MODEL_PATH

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].copy()
    y_cls = df[TARGET_CLS].astype(int)
    y_reg = df[TARGET_REG].astype(float)

    Xtr, Xte, yct, yce = train_test_split(X, y_cls, test_size=0.2, random_state=42, stratify=y_cls)
    Xrtr, Xrte, yrtr, yrte = train_test_split(X, y_reg, test_size=0.2, random_state=42)

    exp_id = get_or_create_experiment()
    with mlflow.start_run(experiment_id=exp_id, run_name="xgb-train") as run:
        # classifier
        cls = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, objective='multi:softprob', eval_metric='mlogloss', random_state=42)
        cls.fit(Xtr, yct)
        ypred = cls.predict(Xte)
        acc = accuracy_score(yce, ypred)
        f1 = f1_score(yce, ypred, average='macro')
        labels = sorted(y_cls.unique().tolist())
        cm = confusion_matrix(yce, ypred, labels=labels)
        fig = _plot_confusion(cm, labels)
        fig_path = "backend/artifacts/confusion_matrix.png"
        fig.savefig(fig_path); plt.close(fig)
        mlflow.log_metric("cls_accuracy", float(acc))
        mlflow.log_metric("cls_f1_macro", float(f1))
        mlflow.log_artifact(fig_path, artifact_path="plots")
        joblib.dump(cls, CLS_MODEL_PATH); mlflow.log_artifact(CLS_MODEL_PATH, artifact_path="models")

        # regressor
        reg = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42)
        reg.fit(Xrtr, yrtr)
        yreg = reg.predict(Xrte)
        import numpy as np
        rmse = float(mean_squared_error(yrte, yreg, squared=False))
        mae = float(mean_absolute_error(yrte, yreg))
        r2 = float(r2_score(yrte, yreg))
        mlflow.log_metric("reg_rmse", rmse)
        mlflow.log_metric("reg_mae", mae)
        mlflow.log_metric("reg_r2", r2)
        joblib.dump(reg, REG_MODEL_PATH); mlflow.log_artifact(REG_MODEL_PATH, artifact_path="models")

        mlflow.log_params({"features": ",".join(FEATURES), "train_rows": len(Xtr), "test_rows": len(Xte)})
    return CLS_MODEL_PATH, REG_MODEL_PATH
