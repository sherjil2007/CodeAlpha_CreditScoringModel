"""Load and validate the project's credit scoring dataset."""
from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "credit_data.csv"
TARGET = "credit_risk"

def load_data(path=DATA_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found: {path}. See README for setup instructions.")
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")
    if df.empty:
        raise ValueError("Dataset is empty.")
    return df
