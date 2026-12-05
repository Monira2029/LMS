
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# =========================================
# 1. Project paths and configuration
# =========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "ml" / "models"
RESULT_DIR = ROOT / "ml" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

TARGET = "target_withdrawn"
GROUP = "id_student"

# =========================================
# 2. Load datasets
# =========================================

print("Loading datasets...")

datasets = {
    "Baseline": {
        "train": pd.read_csv(
            DATA_DIR / "baseline_fair_train.csv"
        ),
        "test": pd.read_csv(
            DATA_DIR / "baseline_fair_test.csv"
        )
    },
    "Advanced": {
        "train": pd.read_csv(
            DATA_DIR / "advanced_train_data.csv"
        ),
        "test": pd.read_csv(
            DATA_DIR / "advanced_test_data.csv"
        )
    }
}

# =========================================
# 3. Define feature columns
# =========================================

baseline_features = [
    "code_module",
    "code_presentation",
    "gender",
    "highest_education",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
    "total_clicks",
    "active_days",
    "first_activity_day",
    "last_activity_day",
    "mean_clicks_per_active_day",
    "activity_span_days",
    "checkpoint_week"
]

advanced_features = [
    col for col in datasets["Advanced"]["train"].columns
    if col not in [GROUP, TARGET]
]

feature_sets = {
    "Baseline": baseline_features,
    "Advanced": advanced_features
}

# =========================================
# 4. Verify same student splits
# =========================================

baseline_train_ids = set(
    datasets["Baseline"]["train"][GROUP]
)

advanced_train_ids = set(
    datasets["Advanced"]["train"][GROUP]
)

baseline_test_ids = set(
    datasets["Baseline"]["test"][GROUP]
)

advanced_test_ids = set(
    datasets["Advanced"]["test"][GROUP]
)

assert baseline_train_ids == advanced_train_ids, (
    "Training student splits are not identical!"
)

assert baseline_test_ids == advanced_test_ids, (
    "Testing student splits are not identical!"
)

assert baseline_train_ids.isdisjoint(baseline_test_ids), (
    "Train/test student overlap detected!"
)

print("Same student splits verified.")

# =========================================
# 5. Create validation split
# =========================================

# Use the same student validation split
# for both Baseline and Advanced experiments.

train_reference = datasets["Baseline"]["train"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
)

train_idx, val_idx = next(
    splitter.split(
        train_reference,
        groups=train_reference[GROUP]
    )
)

# =========================================
# 6. Prepare train/validation/test sets
# =========================================

prepared = {}

for dataset_name, dataset in datasets.items():

    train_df = dataset["train"]
    test_df = dataset["test"]

    train_part = train_df.iloc[train_idx].copy()
    val_part = train_df.iloc[val_idx].copy()

    X_train = train_part[feature_sets[dataset_name]]
    y_train = train_part[TARGET]

    X_val = val_part[feature_sets[dataset_name]]
    y_val = val_part[TARGET]

    X_test = test_df[feature_sets[dataset_name]]
    y_test = test_df[TARGET]

    prepared[dataset_name] = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test
    }

    print(
        f"\n{dataset_name}: "
        f"Train={X_train.shape}, "
        f"Validation={X_val.shape}, "
        f"Test={X_test.shape}"
    )

# =========================================
# 7. Model builder
# =========================================

def build_model(model_name, X):

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    if model_name == "Logistic Regression":

        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE
        )

    elif model_name == "Random Forest":

        classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=18,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    else:
        raise ValueError("Unknown model")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

# =========================================
# 8. Threshold selection using validation
# =========================================

def select_threshold(y_true, probabilities):

    thresholds = np.arange(
        0.10, 0.91, 0.01
    )

    best_threshold = 0.50
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = threshold

    return best_threshold, best_f1

# =========================================
# 9. Train and evaluate four models
# =========================================

results = []
saved_models = {}

for dataset_name in ["Baseline", "Advanced"]:

    data = prepared[dataset_name]

    for model_name in [
        "Logistic Regression",
        "Random Forest"
    ]:

        print(
            f"\nTraining {dataset_name} - {model_name}"
        )

        model = build_model(
            model_name,
            data["X_train"]
        )

        model.fit(
            data["X_train"],
            data["y_train"]
        )

        # Validation probabilities
        val_probabilities = model.predict_proba(
            data["X_val"]
        )[:, 1]

        threshold, validation_f1 = select_threshold(
            data["y_val"],
            val_probabilities
        )

        # Test probabilities
        test_probabilities = model.predict_proba(
            data["X_test"]
        )[:, 1]

        test_predictions = (
            test_probabilities >= threshold
        ).astype(int)

        y_test = data["y_test"]

        # Final test metrics
        accuracy = accuracy_score(
            y_test, test_predictions
        )

        precision = precision_score(
            y_test, test_predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test, test_predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test, test_predictions,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_test, test_probabilities
        )

        pr_auc = average_precision_score(
            y_test, test_probabilities
        )

        cm = confusion_matrix(
            y_test, test_predictions
        )

        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Threshold": threshold,
            "Validation_F1": validation_f1,
            "Test_Accuracy": accuracy,
            "Test_Precision": precision,
            "Test_Recall": recall,
            "Test_F1": f1,
            "Test_ROC_AUC": roc_auc,
            "Test_PR_AUC": pr_auc,
            "TN": cm[0, 0],
            "FP": cm[0, 1],
            "FN": cm[1, 0],
            "TP": cm[1, 1]
        })

        key = f"{dataset_name}_{model_name}"

        saved_models[key] = {
            "model": model,
            "threshold": threshold,
            "feature_columns": feature_sets[dataset_name],
            "target": TARGET
        }

        print("Validation threshold:", threshold)
        print("Validation F1:", round(validation_f1, 4))
        print("Test F1:", round(f1, 4))
        print("Test ROC-AUC:", round(roc_auc, 4))
        print("Test PR-AUC:", round(pr_auc, 4))

# =========================================
# 10. Save results and models
# =========================================

results_df = pd.DataFrame(results)

results_path = (
    RESULT_DIR / "fair_model_comparison.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

model_path = (
    MODEL_DIR / "learnmate_fair_comparison.joblib"
)

joblib.dump(
    saved_models,
    model_path
)

print("\n===================================")
print("FAIR MODEL COMPARISON COMPLETED")
print("===================================")

print(
    results_df.to_string(index=False)
)

print("\nResults saved:", results_path)
print("Models saved:", model_path)
