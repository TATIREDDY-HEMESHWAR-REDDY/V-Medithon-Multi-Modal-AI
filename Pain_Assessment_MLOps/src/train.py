import argparse, os, io, json
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from joblib import dump
from .config import MLFLOW_TRACKING_URI, DATA_PATH, FEATURES, TARGET_CLASS, TARGET_REG, RANDOM_SEED
from .data_loader import load_dataset
from .preprocessing import split_scale, apply_mapping
from .model import build_models

def plot_conf_mat(cm, labels):
    fig = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha='center', va='center')
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    return fig

def main(data_path: str | None = None):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    df = load_dataset(data_path or DATA_PATH)

    # First apply mapping so column names match expected FEATURES
    df = apply_mapping(df)

    # Now check for missing columns after mapping
    missing = [c for c in FEATURES + [TARGET_CLASS, TARGET_REG] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset after mapping: {missing}")

    with mlflow.start_run(run_name="training") as run:
        mlflow.log_param("random_seed", RANDOM_SEED)

        X_train, X_test, y_clf_tr, y_clf_te, y_reg_tr, y_reg_te, scaler = split_scale(df, random_state=RANDOM_SEED)
        clf, reg = build_models()

        mlflow.sklearn.autolog(log_models=False)

        clf.fit(X_train, y_clf_tr)
        reg.fit(X_train, y_reg_tr)

        # Evaluate
        y_clf_pred = clf.predict(X_test)
        y_clf_proba = clf.predict_proba(X_test)
        y_reg_pred = reg.predict(X_test)

        acc = accuracy_score(y_clf_te, y_clf_pred)
        f1m = f1_score(y_clf_te, y_clf_pred, average="macro")
        rmse = mean_squared_error(y_reg_te, y_reg_pred, squared=False)
        r2 = r2_score(y_reg_te, y_reg_pred)

        mlflow.log_metric("clf_accuracy", acc)
        mlflow.log_metric("clf_f1_macro", f1m)
        mlflow.log_metric("reg_rmse", rmse)
        mlflow.log_metric("reg_r2", r2)

        # Confusion matrix
        cm = confusion_matrix(y_clf_te, y_clf_pred, labels=[0,1,2,3])
        fig = plot_conf_mat(cm, labels=[0,1,2,3])
        fig_path = "confusion_matrix.png"
        fig.savefig(fig_path)
        mlflow.log_artifact(fig_path)
        plt.close(fig)

        # Save artifacts
        os.makedirs("artifacts", exist_ok=True)
        dump(clf, "artifacts/model_clf.joblib")
        dump(reg, "artifacts/model_reg.joblib")
        dump(scaler, "artifacts/scaler.joblib")
        mlflow.log_artifacts("artifacts")

        # Log feature list
        with open("artifacts/features.json","w") as f:
            json.dump(FEATURES, f)
        mlflow.log_artifact("artifacts/features.json")

        print("Training complete.")
        print("Run ID:", run.info.run_id)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=None)
    args = parser.parse_args()
    main(args.data_path)