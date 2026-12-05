
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"

test_df = pd.read_csv(DATA_DIR / "test_data.csv")

models = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.joblib"
    ),
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.joblib"
    )
}

TARGET = "target_withdrawn"

excluded_columns = [
    "id_student",
    TARGET,
    "checkpoint_day"
]

results = []

for week in [2, 4, 6, 8]:

    week_df = test_df[
        test_df["checkpoint_week"] == week
    ].copy()

    X = week_df.drop(columns=excluded_columns)
    y = week_df[TARGET]

    for model_name, model in models.items():

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        results.append({
            "Week": week,
            "Model": model_name,
            "Accuracy": accuracy_score(y, predictions),
            "Precision": precision_score(
                y, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y, predictions, zero_division=0
            ),
            "F1": f1_score(
                y, predictions, zero_division=0
            ),
            "ROC_AUC": roc_auc_score(y, probabilities)
        })

result_df = pd.DataFrame(results)

print("\nCHECKPOINT-WISE MODEL COMPARISON")
print("=" * 80)

print(
    result_df.round(4).to_string(index=False)
)

output_path = MODEL_DIR / "model_comparison.csv"

result_df.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
