
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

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
# 2. Load training and testing data
# --------------------------------

print("Loading training and testing datasets...")

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

TARGET = "target_withdrawn"

# --------------------------------
# 3. Select features
# --------------------------------

# checkpoint_day is redundant because checkpoint_week
# already represents the same observation checkpoint.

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
# 4. Identify column types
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

print("\nNumeric features:", numeric_features)
print("\nCategorical features:", categorical_features)

# --------------------------------
# 5. Preprocessing
# --------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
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
# 6. Create models
# --------------------------------

dummy_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", DummyClassifier(strategy="prior"))
    ]
)

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)

# --------------------------------
# 7. Evaluation function
# --------------------------------

def evaluate_model(model, X, y, model_name):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    print("\n" + "=" * 55)
    print(f"MODEL: {model_name}")
    print("=" * 55)

    print("Accuracy:", round(accuracy_score(y, predictions), 4))

    print("Precision:", round(
        precision_score(y, predictions, zero_division=0), 4
    ))

    print("Recall:", round(
        recall_score(y, predictions, zero_division=0), 4
    ))

    print("F1-score:", round(
        f1_score(y, predictions, zero_division=0), 4
    ))

    print("ROC-AUC:", round(
        roc_auc_score(y, probabilities), 4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y,
        predictions,
        target_names=["Not Withdrawn", "Withdrawn"],
        zero_division=0
    ))

# --------------------------------
# 8. Train Dummy baseline
# --------------------------------

print("\nTraining Dummy Classifier...")

dummy_model.fit(X_train, y_train)

evaluate_model(
    dummy_model,
    X_test,
    y_test,
    "Dummy Classifier"
)

# --------------------------------
# 9. Train Logistic Regression
# --------------------------------

print("\nTraining Logistic Regression...")

logistic_model.fit(X_train, y_train)

evaluate_model(
    logistic_model,
    X_test,
    y_test,
    "Logistic Regression"
)

# --------------------------------
# 10. Save trained model
# --------------------------------

model_path = MODEL_DIR / "logistic_regression.joblib"

joblib.dump(logistic_model, model_path)

print("\nModel saved successfully!")
print("Model path:", model_path)
