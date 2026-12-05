
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score
)

# =====================================
# 1. Paths and configuration
# =====================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "ml" / "results"
MODEL_DIR = ROOT / "ml" / "models"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_withdrawn"
GROUP = "id_student"

# =====================================
# 2. Load data
# =====================================

train_df = pd.read_csv(
    DATA_DIR / "advanced_train_data.csv"
)

test_df = pd.read_csv(
    DATA_DIR / "advanced_test_data.csv"
)

baseline_df = pd.read_csv(
    DATA_DIR / "baseline_fair_train.csv"
)

baseline_test = pd.read_csv(
    DATA_DIR / "baseline_fair_test.csv"
)

# =====================================
# 3. Define feature groups
# =====================================

all_features = [
    c for c in train_df.columns
    if c not in [GROUP, TARGET]
]

baseline_features = [
    c for c in baseline_df.columns
    if c not in [GROUP, TARGET]
]

weekly_activity = [
    f"clicks_w{i}" for i in range(1, 9)
] + [
    f"active_days_w{i}" for i in range(1, 9)
]

temporal_dynamics = [
    "latest_week_clicks",
    "previous_week_clicks",
    "click_change",
    "click_change_rate",
    "weekly_clicks_mean",
    "weekly_clicks_std",
    "weekly_clicks_cv",
    "active_weeks",
    "weekly_active_days_mean",
    "decline_streak",
    "recovery_signal",
    "recovery_ratio",
    "onboarding_clicks",
    "onboarding_active_days"
]

# Verify expected columns
for col in weekly_activity + temporal_dynamics:
    if col not in all_features:
        raise ValueError(
            f"Expected feature missing: {col}"
        )

# =====================================
# 4. Define ablation experiments
# =====================================

experiments = {
    "Baseline": baseline_features,

    "Full Advanced": all_features,

    "Without Weekly Activity": [
        c for c in all_features
        if c not in weekly_activity
    ],

    "Without Temporal Dynamics": [
        c for c in all_features
        if c not in temporal_dynamics
    ]
}

# =====================================
# 5. Verify identical student split
# =====================================

assert set(train_df[GROUP]) == set(
    baseline_df[GROUP]
)

assert set(test_df[GROUP]) == set(
    baseline_test[GROUP]
)

assert set(train_df[GROUP]).isdisjoint(
    set(test_df[GROUP])
)

# =====================================
# 6. Same validation split
# =====================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        train_df,
        groups=train_df[GROUP]
    )
)

# =====================================
# 7. Model builder
# =====================================

def build_model(X):

    categorical = X.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numerical = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numerical),
        ("categorical", categorical_pipeline, categorical)
    ])

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

# =====================================
# 8. Threshold selection
# =====================================

def find_best_threshold(y_true, probabilities):

    best_threshold = 0.50
    best_score = -1

    for threshold in np.arange(0.10, 0.91, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score

# =====================================
# 9. Run experiments
# =====================================

results = []

for experiment_name, features in experiments.items():

    print("\n" + "=" * 55)
    print("Experiment:", experiment_name)
    print("Feature count:", len(features))
    print("=" * 55)

    X_train = train_df.iloc[train_idx][features]
    y_train = train_df.iloc[train_idx][TARGET]

    X_val = train_df.iloc[val_idx][features]
    y_val = train_df.iloc[val_idx][TARGET]

    X_test = test_df[features]
    y_test = test_df[TARGET]

    model = build_model(X_train)

    model.fit(X_train, y_train)

    # Validation
    val_prob = model.predict_proba(X_val)[:, 1]

    threshold, val_f1 = find_best_threshold(
        y_val,
        val_prob
    )

    # Test
    test_prob = model.predict_proba(X_test)[:, 1]

    test_pred = (
        test_prob >= threshold
    ).astype(int)

    results.append({
        "Experiment": experiment_name,
        "Feature_Count": len(features),
        "Threshold": threshold,
        "Validation_F1": val_f1,
        "Test_Accuracy": accuracy_score(
            y_test, test_pred
        ),
        "Test_Precision": precision_score(
            y_test, test_pred, zero_division=0
        ),
        "Test_Recall": recall_score(
            y_test, test_pred, zero_division=0
        ),
        "Test_F1": f1_score(
            y_test, test_pred, zero_division=0
        ),
        "Test_ROC_AUC": roc_auc_score(
            y_test, test_prob
        ),
        "Test_PR_AUC": average_precision_score(
            y_test, test_prob
        )
    })

    print("Threshold:", round(threshold, 2))
    print("Validation F1:", round(val_f1, 4))
    print("Test F1:", round(results[-1]["Test_F1"], 4))
    print("Test ROC-AUC:", round(
        results[-1]["Test_ROC_AUC"], 4
    ))

# =====================================
# 10. Save results
# =====================================

results_df = pd.DataFrame(results)

output_path = RESULT_DIR / "ablation_results.csv"

results_df.to_csv(
    output_path,
    index=False
)

print("\nABlation study completed!")

print(results_df.to_string(index=False))

print("\nSaved:", output_path)
