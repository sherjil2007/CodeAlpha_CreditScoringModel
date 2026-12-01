"""Evaluation metrics and model-selection helpers."""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def calculate_metrics(model, X_test, y_test):
    pred = model.predict(X_test)
    out = {"Accuracy": accuracy_score(y_test, pred),
           "Precision": precision_score(y_test, pred, pos_label="Bad", zero_division=0),
           "Recall": recall_score(y_test, pred, pos_label="Bad", zero_division=0),
           "F1-Score": f1_score(y_test, pred, pos_label="Bad", zero_division=0)}
    try:
        probs = model.predict_proba(X_test)
        classes = list(model.classes_)
        bad_idx = classes.index("Bad")
        out["ROC-AUC"] = roc_auc_score((y_test == "Bad").astype(int), probs[:, bad_idx])
    except Exception:
        out["ROC-AUC"] = float("nan")
    return out
