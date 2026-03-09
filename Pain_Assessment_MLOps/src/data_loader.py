import pandas as pd
from .config import DATA_PATH

def load_dataset(path: str | None = None) -> pd.DataFrame:
    csv_path = path or DATA_PATH
    df = pd.read_csv(csv_path)
    return df
