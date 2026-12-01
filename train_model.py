"""Train, compare, evaluate and save complete credit-risk pipelines."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from data_loader import load_data, TARGET
from src.preprocessing import make_preprocessor
from src.evaluation import calculate_metrics
from src.visualization import save_confusion_matrix, save_accuracy_chart, save_roc

ROOT = Path(__file__).parent
MODELS = ROOT / "models"; REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)

def main():
    df = load_data()
    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    algorithms = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    results, trained = {}, {}
    for name, estimator in algorithms.items():
        pipe = Pipeline([("preprocessor", make_preprocessor(X_train)), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        results[name] = calculate_metrics(pipe, X_test, y_test)
        trained[name] = pipe
        print(f"Finished: {name}")
    table = pd.DataFrame(results).T.sort_values(["Recall", "F1-Score", "ROC-AUC"], ascending=False)
    best_name = table.index[0]; best_model = trained[best_name]
    joblib.dump(best_model, MODELS / "credit_scoring_model.pkl")
    table.to_csv(REPORTS / "model_metrics.csv")
    (REPORTS / "training_summary.json").write_text(json.dumps({"best_model": best_name, "selection_rule": "Highest Bad-risk recall, then F1, then ROC-AUC", "metrics": table.to_dict(orient="index")}, indent=2))
    save_confusion_matrix(best_model, X_test, y_test, REPORTS / "confusion_matrix.png")
    save_accuracy_chart(table, REPORTS / "accuracy_comparison.png")
    save_roc(best_model, X_test, y_test, REPORTS / "roc_curve.png")
    # Feature importance for the selected tree-based model, when supported.
    clf = best_model.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        names = best_model.named_steps["preprocessor"].get_feature_names_out()
        importance = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False).head(20)
        importance.to_csv(REPORTS / "feature_importance.csv")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6)); importance.sort_values().plot.barh(ax=ax)
        ax.set_title("Top Feature Importances"); fig.tight_layout(); fig.savefig(REPORTS / "feature_importance.png", dpi=160); plt.close(fig)
    print("\nModel comparison (higher recall/F1 is better for Bad-risk class):")
    print(table.round(3)); print(f"\nSelected model: {best_name}")
    print(f"Saved: {MODELS / 'credit_scoring_model.pkl'}")

if __name__ == "__main__": main()
