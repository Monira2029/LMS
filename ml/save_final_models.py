
from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "train_data.csv")

TARGET = "target_withdrawn"
EXCLUDED = ["id_student", TARGET, "checkpoint_day"]

X_train = train_df.drop(columns=EXCLUDED)
y_train = train_df[TARGET]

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

classifiers = {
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

# Train both final pipelines on the complete training data
trained_models = {}

for name, classifier in classifiers.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    trained_models[name] = pipeline

# Save the selected model and threshold for each checkpoint
checkpoint_configs = {
    2: ("Random Forest", 0.50),
    4: ("Logistic Regression", 0.50),
    6: ("Logistic Regression", 0.50),
    8: ("Random Forest", 0.45)
}

final_bundle = {
    "models": trained_models,
    "checkpoint_configs": checkpoint_configs,
    "feature_columns": X_train.columns.tolist(),
    "target": TARGET
}

output_path = MODEL_DIR / "learnmate_final_models.joblib"

joblib.dump(final_bundle, output_path)

print("Final models saved successfully!")
print("Model file:", output_path)
print("\nCheckpoint configurations:")

for week, (model_name, threshold) in checkpoint_configs.items():
    print(
        f"Week {week}: {model_name}, "
        f"threshold={threshold}"
    )
