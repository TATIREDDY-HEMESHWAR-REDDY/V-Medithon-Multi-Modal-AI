# Pain Assessment MLOps

Trains two XGBoost models on 17 physiological, behavioural and self-reported features (heart rate, HRV, blood pressure, SpO2, EDA, facial expression score, vocal stress, movement, sleep, medication, self-reported score and more):

- a classifier for pain level (4 classes)
- a regressor for pain score

Features are standardised, the split is 80/20 stratified on pain level (seed 42), and every run is tracked in MLflow (parameters, metrics, confusion matrix, model artifacts). `start_server.py` trains on first start if no artifacts exist, then streams simulated sensor readings through the models.

## Results (held-out 20%, 100 rows)

| Metric | Original run (xgboost 2.0.3) | Re-run (xgboost 3.5.0) |
| --- | --- | --- |
| Pain level accuracy | 0.71 | 0.72 |
| Pain level macro F1 | 0.56 | 0.58 |
| Pain score R² | 0.69 | 0.71 |
| Pain score RMSE | 1.18 | 1.14 |

Macro F1 is lower than accuracy because the lowest pain level has only 10 training rows.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mlflow server --host 127.0.0.1 --port 5000    # in one terminal
python -m src.train                           # train and log a run
python start_server.py                        # API + live prediction loop
```
`MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5000`) and `DATA_PATH` can be set in `.env`.
