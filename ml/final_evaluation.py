
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

TARGET = "target_withdrawn"
GROUP = "id_student"
EXCLUDED = [GROUP, TARGET, "checkpoint_day"]

X_train = train_df.drop(columns=EXCLUDED)
y_train = train_df[TARGET]

# Preprocessing
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category", "bool"]
).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Model definitions
model_definitions = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# Validation-selected configurations
selected_configs = {
    2: ("Random Forest", 0.50),
    4: ("Logistic Regression", 0.50),
    6: ("Logistic Regression", 0.50),
    8: ("Random Forest", 0.45)
}

# Train each model on the complete training set
trained_models = {}

for name, classifier in model_definitions.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    trained_models[name] = pipeline

results = []

print("\nFINAL TEST SET EVALUATION")
print("=" * 90)

for week, (model_name, threshold) in selected_configs.items():

    week_df = test_df[
        test_df["checkpoint_week"] == week
    ].copy()

    X_test = week_df.drop(columns=EXCLUDED)
    y_test = week_df[TARGET]

    model = trained_models[model_name]

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    cm = confusion_matrix(y_test, predictions)

    results.append({
        "Week": week,
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": auc
    })

    print(f"\nWeek {week} | {model_name} | Threshold {threshold}")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1       :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))
    print("Confusion Matrix:\n", cm)

result_df = pd.DataFrame(results)

output_path = MODEL_DIR / "final_test_results.csv"
result_df.to_csv(output_path, index=False)

print("\nFINAL SUMMARY")
print(result_df.round(4).to_string(index=False))
print("\nSaved:", output_path)
