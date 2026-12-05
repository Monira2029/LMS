
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------
# 1. Project paths
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"
RESULT_DIR = PROJECT_ROOT / "ml" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "advanced_train_data.csv"
TEST_FILE = DATA_DIR / "advanced_test_data.csv"

# --------------------------------
# 2. Load datasets
# --------------------------------

print("Loading advanced training and testing data...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# --------------------------------
# 3. Define target and features
# --------------------------------

TARGET = "target_withdrawn"

EXCLUDED_COLUMNS = [
    "id_student",
    TARGET
]

FEATURE_COLUMNS = [
    col for col in train_df.columns
    if col not in EXCLUDED_COLUMNS
]

X_train = train_df[FEATURE_COLUMNS].copy()
y_train = train_df[TARGET].copy()

X_test = test_df[FEATURE_COLUMNS].copy()
y_test = test_df[TARGET].copy()

# Ensure same feature order
X_test = X_test[FEATURE_COLUMNS]

print("\nTotal features:", len(FEATURE_COLUMNS))

# --------------------------------
# 4. Identify feature types
# --------------------------------

CATEGORICAL_FEATURES = [
    "code_module",
    "code_presentation",
    "gender",
    "highest_education",
    "age_band"
]

NUMERICAL_FEATURES = [
    col for col in FEATURE_COLUMNS
    if col not in CATEGORICAL_FEATURES
]

print("Categorical features:", len(CATEGORICAL_FEATURES))
print("Numerical features:", len(NUMERICAL_FEATURES))

# --------------------------------
# 5. Build preprocessing pipeline
# --------------------------------

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        NUMERICAL_FEATURES
    ),
    (
        "categorical",
        categorical_pipeline,
        CATEGORICAL_FEATURES
    )
])

# --------------------------------
# 6. Define models
# --------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )
        )
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=18,
                min_samples_split=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ])
}

# --------------------------------
# 7. Train and evaluate
# --------------------------------

all_results = []
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    model.fit(X_train, y_train)

    trained_models[model_name] = model

    # Predict on untouched test data
    y_probability = model.predict_proba(X_test)[:, 1]

    # Use 0.50 threshold for initial comparison
    y_prediction = (
        y_probability >= 0.50
    ).astype(int)

    # Evaluate each checkpoint separately
    for week in [2, 4, 6, 8]:

        mask = (
            test_df["checkpoint_week"] == week
        )

        y_true_week = y_test.loc[mask]
        y_pred_week = y_prediction[mask]
        y_prob_week = y_probability[mask]

        results = {
            "Week": week,
            "Model": model_name,
            "Threshold": 0.50,
            "Accuracy": accuracy_score(
                y_true_week,
                y_pred_week
            ),
            "Precision": precision_score(
                y_true_week,
                y_pred_week,
                zero_division=0
            ),
            "Recall": recall_score(
                y_true_week,
                y_pred_week,
                zero_division=0
            ),
            "F1": f1_score(
                y_true_week,
                y_pred_week,
                zero_division=0
            ),
            "ROC_AUC": roc_auc_score(
                y_true_week,
                y_prob_week
            )
        }

        all_results.append(results)

        cm = confusion_matrix(
            y_true_week,
            y_pred_week
        )

        print(f"\nWeek {week}")
        print("Accuracy:", round(results["Accuracy"], 4))
        print("Precision:", round(results["Precision"], 4))
        print("Recall:", round(results["Recall"], 4))
        print("F1:", round(results["F1"], 4))
        print("ROC-AUC:", round(results["ROC_AUC"], 4))
        print("Confusion Matrix:")
        print(cm)

# --------------------------------
# 8. Save evaluation results
# --------------------------------

results_df = pd.DataFrame(all_results)

results_path = (
    RESULT_DIR / "advanced_model_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\n" + "=" * 60)
print("ADVANCED MODEL COMPARISON")
print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)

print("\nResults saved:", results_path)

# --------------------------------
# 9. Save trained model artifact
# --------------------------------

artifact = {
    "models": trained_models,
    "feature_columns": FEATURE_COLUMNS,
    "target": TARGET,
    "threshold": 0.50,
    "categorical_features": CATEGORICAL_FEATURES,
    "numerical_features": NUMERICAL_FEATURES
}

model_path = (
    MODEL_DIR / "learnmate_advanced_models.joblib"
)

joblib.dump(
    artifact,
    model_path
)

print("\nAdvanced models saved successfully!")
print("Model artifact:", model_path)

print("\nTraining and evaluation completed!")
