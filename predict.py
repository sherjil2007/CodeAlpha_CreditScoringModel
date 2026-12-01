"""Load the saved pipeline and predict risk for a new applicant."""
from pathlib import Path
import joblib
import pandas as pd
MODEL_PATH = Path(__file__).parent / "models" / "credit_scoring_model.pkl"

def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError("Trained model not found. Run: python train_model.py")
    return joblib.load(path)

def predict_applicant(applicant, model=None):
    model = model or load_model()
    frame = pd.DataFrame([applicant])
    prediction = model.predict(frame)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(frame)[0]
        probabilities = dict(zip(model.classes_, values))
    return prediction, probabilities
