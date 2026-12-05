
from pathlib import Path
import pandas as pd

# ---------------------------------
# 1. Project paths
# ---------------------------------

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "processed" / "advanced_train_data.csv"
TEST_PATH = ROOT / "data" / "processed" / "advanced_test_data.csv"

OUTPUT_DIR = ROOT / "data" / "processed"

# ---------------------------------
# 2. Load existing split
# ---------------------------------

print("Loading existing train/test datasets...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

# ---------------------------------
# 3. Define original baseline features
# ---------------------------------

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

target = "target_withdrawn"

# ---------------------------------
# 4. Validate columns
# ---------------------------------

required_columns = baseline_features + [target, "id_student"]

for name, df in [
    ("Train", train_df),
    ("Test", test_df)
]:
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )

# ---------------------------------
# 5. Keep only baseline columns
# ---------------------------------

baseline_train = train_df[
    ["id_student"] + baseline_features + [target]
].copy()

baseline_test = test_df[
    ["id_student"] + baseline_features + [target]
].copy()

# ---------------------------------
# 6. Verify student separation
# ---------------------------------

train_students = set(baseline_train["id_student"])
test_students = set(baseline_test["id_student"])

overlap = train_students.intersection(test_students)

assert len(overlap) == 0, (
    "Student overlap detected!"
)

# ---------------------------------
# 7. Save datasets
# ---------------------------------

baseline_train.to_csv(
    OUTPUT_DIR / "baseline_fair_train.csv",
    index=False
)

baseline_test.to_csv(
    OUTPUT_DIR / "baseline_fair_test.csv",
    index=False
)

print("\nFair baseline datasets created!")

print("Baseline features:", len(baseline_features))

print(
    "Train:",
    baseline_train.shape,
    "| Unique students:",
    baseline_train["id_student"].nunique()
)

print(
    "Test:",
    baseline_test.shape,
    "| Unique students:",
    baseline_test["id_student"].nunique()
)

print("\nStudent overlap:", len(overlap))

print("\nSaved:")
print("data/processed/baseline_fair_train.csv")
print("data/processed/baseline_fair_test.csv")
