import mlflow

def log_params_dict(d):
    """
    For static metadata use params, 
    but for streaming IoT values we log them as metrics.
    """
    for k, v in d.items():
        try:
            mlflow.log_metric(k, float(v))
        except Exception:
            pass

