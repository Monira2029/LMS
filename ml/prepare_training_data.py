
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# --------------------------------
# 1. Project paths
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "early_warning_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 2. Load processed dataset
# --------------------------------

print("Loading advanced feature dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)

# --------------------------------
# 3. Basic validation
# --------------------------------

required_columns = [
    "id_student",
    "code_module",
    "code_presentation",
    "checkpoint_week",
    "target_withdrawn",
    "total_clicks",
    "active_days",
    "click_change",
    "weekly_clicks_std",
    "decline_streak",
    "recovery_signal"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# --------------------------------
# 4. Check duplicate records
# --------------------------------

duplicate_count = df.duplicated(
    subset=[
        "id_student",
        "code_module",
        "code_presentation",
        "checkpoint_week"
    ]
).sum()

print("Duplicate snapshot records:", duplicate_count)

if duplicate_count > 0:
    raise ValueError(
        "Duplicate student-course-checkpoint records detected!"
    )

# --------------------------------
# 5. Check checkpoint values
# --------------------------------

valid_checkpoints = [2, 4, 6, 8]

if not df["checkpoint_week"].isin(
    valid_checkpoints
).all():
    raise ValueError("Invalid checkpoint values found!")

# --------------------------------
# 6. Check future activity leakage
# --------------------------------

for checkpoint in valid_checkpoints:

    checkpoint_data = df[
        df["checkpoint_week"] == checkpoint
    ]

    for future_week in range(checkpoint + 1, 9):

        click_col = f"clicks_w{future_week}"
        days_col = f"active_days_w{future_week}"

        if (checkpoint_data[click_col] != 0).any():
            raise ValueError(
                f"Future leakage detected: {click_col}"
            )

        if (checkpoint_data[days_col] != 0).any():
            raise ValueError(
                f"Future leakage detected: {days_col}"
            )

print("Future activity leakage checks passed!")

# --------------------------------
# 7. Define features and target
# --------------------------------

target = df["target_withdrawn"]

# Student ID is used only for grouping.
# It must not be a predictive feature.

excluded_columns = [
    "id_student",
    "target_withdrawn"
]

X = df.drop(columns=excluded_columns)
y = target

groups = df["id_student"]

# --------------------------------
# 8. Group-wise train/test split
# --------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# --------------------------------
# 9. Verify no student overlap
# --------------------------------

train_students = set(
    train_df["id_student"]
)

test_students = set(
    test_df["id_student"]
)

overlap = train_students.intersection(
    test_students
)

assert len(overlap) == 0, (
    "Data leakage: student IDs overlap!"
)

print("\nStudent overlap:", len(overlap))

# --------------------------------
# 10. Verify feature columns
# --------------------------------

feature_columns = [
    col for col in train_df.columns
    if col not in excluded_columns
]

assert "id_student" not in feature_columns
assert "target_withdrawn" not in feature_columns

print("\nTotal predictive features:", len(feature_columns))

# --------------------------------
# 11. Print split information
# --------------------------------

print("\nTRAINING DATA")
print("Shape:", train_df.shape)
print(
    "Unique students:",
    train_df["id_student"].nunique()
)

print("\nTESTING DATA")
print("Shape:", test_df.shape)
print(
    "Unique students:",
    test_df["id_student"].nunique()
)

print("\nTraining target distribution:")
print(
    train_df["target_withdrawn"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nTesting target distribution:")
print(
    test_df["target_withdrawn"]
    .value_counts(normalize=True)
    .round(3)
)

print("\nTraining checkpoint distribution:")
print(
    train_df["checkpoint_week"]
    .value_counts()
    .sort_index()
)

print("\nTesting checkpoint distribution:")
print(
    test_df["checkpoint_week"]
    .value_counts()
    .sort_index()
)

# --------------------------------
# 12. Save advanced datasets
# --------------------------------

train_path = (
    OUTPUT_DIR / "advanced_train_data.csv"
)

test_path = (
    OUTPUT_DIR / "advanced_test_data.csv"
)

train_df.to_csv(
    train_path,
    index=False
)

test_df.to_csv(
    test_path,
    index=False
)

print("\nAdvanced training datasets saved successfully!")

print("Train:", train_path)
print("Test:", test_path)

print("\nOriginal baseline train/test files were not overwritten.")
