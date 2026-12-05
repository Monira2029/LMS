
from pathlib import Path

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"

train_df = pd.read_csv(DATA_DIR / "train_data.csv")

TARGET = "target_withdrawn"
GROUP = "id_student"

# Student-wise train/validation split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(train_df, groups=train_df[GROUP])
)

fit_df = train_df.iloc[train_idx].copy()
val_df = train_df.iloc[val_idx].copy()

print("TRAINING STUDENTS:", fit_df[GROUP].nunique())
print("VALIDATION STUDENTS:", val_df[GROUP].nunique())

overlap = set(fit_df[GROUP]) & set(val_df[GROUP])
print("STUDENT OVERLAP:", len(overlap))

# Features
excluded = [GROUP, TARGET, "checkpoint_day"]

X_fit = fit_df.drop(columns=excluded)
y_fit = fit_df[TARGET]

# Preprocessing
numeric_features = X_fit.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_fit.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Models
models = {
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

thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

results = []

for model_name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_fit, y_fit)

    for week in [2, 4, 6, 8]:

        week_df = val_df[
            val_df["checkpoint_week"] == week
        ].copy()

        X_val = week_df.drop(columns=excluded)
        y_val = week_df[TARGET]

        probabilities = pipeline.predict_proba(X_val)[:, 1]

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            results.append({
                "Week": week,
                "Model": model_name,
                "Threshold": threshold,
                "Precision": precision_score(
                    y_val, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_val, predictions, zero_division=0
                ),
                "F1": f1_score(
                    y_val, predictions, zero_division=0
                )
            })

result_df = pd.DataFrame(results)

print("\nVALIDATION THRESHOLD ANALYSIS")
print("=" * 100)

print(
    result_df.round(4).to_string(index=False)
)

output_path = MODEL_DIR / "threshold_analysis.csv"
result_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
