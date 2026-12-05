
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# 1. Paths
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 2. Load datasets
# --------------------------------

print("Loading datasets...")

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

TARGET = "target_withdrawn"

# --------------------------------
# 3. Prepare features
# --------------------------------

excluded_columns = [
    "id_student",
    TARGET,
    "checkpoint_day"
]

X_train = train_df.drop(columns=excluded_columns)
X_test = test_df.drop(columns=excluded_columns)

y_train = train_df[TARGET]
y_test = test_df[TARGET]

# --------------------------------
# 4. Identify feature types
# --------------------------------

categorical_features = [
    "code_module",
    "code_presentation",
    "gender",
    "highest_education",
    "age_band"
]

numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

# --------------------------------
# 5. Preprocessing
# --------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)

# --------------------------------
# 6. Random Forest model
# --------------------------------

random_forest = Pipeline(
    steps=[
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
    ]
)

# --------------------------------
# 7. Train
# --------------------------------

print("\nTraining Random Forest...")

random_forest.fit(X_train, y_train)

print("Training completed!")

# --------------------------------
# 8. Evaluate
# --------------------------------

predictions = random_forest.predict(X_test)

probabilities = random_forest.predict_proba(X_test)[:, 1]

print("\n" + "=" * 55)
print("RANDOM FOREST EVALUATION")
print("=" * 55)

print(
    "Accuracy:",
    round(accuracy_score(y_test, predictions), 4)
)

print(
    "Precision:",
    round(precision_score(y_test, predictions, zero_division=0), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, predictions, zero_division=0), 4)
)

print(
    "F1-score:",
    round(f1_score(y_test, predictions, zero_division=0), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, probabilities), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Not Withdrawn", "Withdrawn"],
        zero_division=0
    )
)

# --------------------------------
# 9. Save model
# --------------------------------

model_path = MODEL_DIR / "random_forest.joblib"

joblib.dump(random_forest, model_path)

print("\nRandom Forest saved successfully!")
print("Model path:", model_path)
