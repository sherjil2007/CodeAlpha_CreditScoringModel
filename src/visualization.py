"""Plotting helpers for reports and dashboard."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

def save_confusion_matrix(model, X_test, y_test, output_path):
    labels = ["Good", "Bad"]
    cm = confusion_matrix(y_test, model.predict(X_test), labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Actual risk"); ax.set_title("Confusion Matrix")
    fig.tight_layout(); fig.savefig(output_path, dpi=160); plt.close(fig)

def save_accuracy_chart(metrics, output_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(metrics.index, metrics["Accuracy"])
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy"); ax.set_title("Model Accuracy Comparison")
    ax.tick_params(axis="x", rotation=15); fig.tight_layout(); fig.savefig(output_path, dpi=160); plt.close(fig)

def save_roc(model, X_test, y_test, output_path):
    if not hasattr(model, "predict_proba"): return
    classes = list(model.classes_)
    if "Bad" not in classes: return
    fpr, tpr, _ = roc_curve((y_test == "Bad").astype(int), model.predict_proba(X_test)[:, classes.index("Bad")])
    fig, ax = plt.subplots(figsize=(5, 4)); ax.plot(fpr, tpr, label="Model"); ax.plot([0, 1], [0, 1], linestyle="--", label="Baseline")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.set_title("ROC Curve"); ax.legend(); fig.tight_layout(); fig.savefig(output_path, dpi=160); plt.close(fig)
