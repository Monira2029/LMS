
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------
# 1. Project paths
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 2. Load datasets
# --------------------------------

print("Loading datasets...")

student_info = pd.read_csv(
    DATA_DIR / "studentInfo.csv"
)

student_vle = pd.read_csv(
    DATA_DIR / "studentVle.csv",
    dtype={
        "code_module": "category",
        "code_presentation": "category",
        "id_student": "int32",
        "id_site": "int32",
        "date": "int16",
        "sum_click": "int32"
    }
)

# --------------------------------
# 3. Define student-course keys
# --------------------------------

keys = [
    "code_module",
    "code_presentation",
    "id_student"
]

assert not student_info.duplicated(keys).any(), (
    "Duplicate student-course records found!"
)

# --------------------------------
# 4. Create binary target
# --------------------------------

student_info["target_withdrawn"] = (
    student_info["final_result"] == "Withdrawn"
).astype("int8")

base_data = student_info[
    keys + [
        "gender",
        "highest_education",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "target_withdrawn"
    ]
].copy()

# --------------------------------
# 5. Define checkpoints
# --------------------------------

checkpoints = {
    2: 14,
    4: 28,
    6: 42,
    8: 56
}

# --------------------------------
# 6. Build weekly activity table
# --------------------------------

print("Building weekly activity table...")

weekly_data = student_vle.loc[
    (student_vle["date"] >= 0) &
    (student_vle["date"] <= 56),
    keys + ["date", "sum_click"]
].copy()

# Week 1: days 0-7
# Week 2: days 8-14, etc.
weekly_data["week_number"] = (
    (weekly_data["date"].clip(lower=1) - 1) // 7 + 1
).astype("int8")

weekly_activity = (
    weekly_data
    .groupby(
        keys + ["week_number"],
        observed=True
    )
    .agg(
        weekly_clicks=("sum_click", "sum"),
        weekly_active_days=("date", "nunique")
    )
    .reset_index()
)

weekly_clicks = weekly_activity.pivot(
    index=keys,
    columns="week_number",
    values="weekly_clicks"
)

weekly_days = weekly_activity.pivot(
    index=keys,
    columns="week_number",
    values="weekly_active_days"
)

# Ensure all eight weeks exist
for week in range(1, 9):

    if week not in weekly_clicks.columns:
        weekly_clicks[week] = 0

    if week not in weekly_days.columns:
        weekly_days[week] = 0

weekly_clicks = (
    weekly_clicks
    .reindex(columns=range(1, 9), fill_value=0)
    .fillna(0)
)

weekly_days = (
    weekly_days
    .reindex(columns=range(1, 9), fill_value=0)
    .fillna(0)
)

weekly_clicks.columns = [
    f"clicks_w{i}" for i in range(1, 9)
]

weekly_days.columns = [
    f"active_days_w{i}" for i in range(1, 9)
]

weekly_clicks = weekly_clicks.reset_index()
weekly_days = weekly_days.reset_index()

weekly_features = weekly_clicks.merge(
    weekly_days,
    on=keys,
    how="inner"
)

# --------------------------------
# 7. Helper functions
# --------------------------------

def calculate_decline_streak(values):

    streak = 0

    for i in range(len(values) - 1, 0, -1):

        if values[i] < values[i - 1]:
            streak += 1
        else:
            break

    return streak


def calculate_recovery(values):

    if len(values) < 3:
        return 0, 0.0

    previous_decline = (
        values[-2] < values[-3]
    )

    current_recovery = (
        values[-1] > values[-2]
    )

    if previous_decline and current_recovery:

        recovery_ratio = (
            (values[-1] - values[-2]) /
            (values[-2] + 1)
        )

        return 1, float(recovery_ratio)

    return 0, 0.0


# --------------------------------
# 8. Build checkpoint snapshots
# --------------------------------

all_snapshots = []

for checkpoint_week, cutoff_day in checkpoints.items():

    print(
        f"\nBuilding Week {checkpoint_week} features..."
    )

    # Only activity up to the checkpoint
    vle_cutoff = student_vle.loc[
        student_vle["date"] <= cutoff_day,
        keys + ["date", "sum_click"]
    ]

    # Cumulative activity
    activity = (
        vle_cutoff
        .groupby(keys, observed=True)
        .agg(
            total_clicks=("sum_click", "sum"),
            active_days=("date", "nunique"),
            first_activity_day=("date", "min"),
            last_activity_day=("date", "max")
        )
        .reset_index()
    )

    snapshot = base_data.merge(
        activity,
        on=keys,
        how="left"
    )

    # Handle students without activity
    snapshot["total_clicks"] = (
        snapshot["total_clicks"].fillna(0)
    )

    snapshot["active_days"] = (
        snapshot["active_days"].fillna(0)
    )

    snapshot["first_activity_day"] = (
        snapshot["first_activity_day"].fillna(-1)
    )

    snapshot["last_activity_day"] = (
        snapshot["last_activity_day"].fillna(-1)
    )

    # Original features
    snapshot["mean_clicks_per_active_day"] = (
        snapshot["total_clicks"] /
        snapshot["active_days"].replace(0, 1)
    )

    snapshot["activity_span_days"] = (
        snapshot["last_activity_day"] -
        snapshot["first_activity_day"]
    )

    snapshot.loc[
        snapshot["active_days"] == 0,
        "activity_span_days"
    ] = 0

    # --------------------------------
    # Merge weekly features
    # --------------------------------

    snapshot = snapshot.merge(
        weekly_features,
        on=keys,
        how="left"
    )

    click_columns = [
        f"clicks_w{i}" for i in range(1, 9)
    ]

    day_columns = [
        f"active_days_w{i}" for i in range(1, 9)
    ]

    snapshot[click_columns + day_columns] = (
        snapshot[click_columns + day_columns]
        .fillna(0)
    )

    # --------------------------------
    # IMPORTANT: Future leakage prevention
    # --------------------------------

    # Remove future weekly information from this snapshot.
    # Example: Week 2 snapshot cannot see Week 3-8.

    for future_week in range(checkpoint_week + 1, 9):

        snapshot[f"clicks_w{future_week}"] = 0

        snapshot[f"active_days_w{future_week}"] = 0

    # Only observed weeks are used for calculations
    observed_clicks = snapshot[
        [
            f"clicks_w{i}"
            for i in range(1, checkpoint_week + 1)
        ]
    ]

    observed_days = snapshot[
        [
            f"active_days_w{i}"
            for i in range(1, checkpoint_week + 1)
        ]
    ]

    click_array = observed_clicks.to_numpy(
        dtype=np.float64
    )

    day_array = observed_days.to_numpy(
        dtype=np.float64
    )

    # --------------------------------
    # Advanced behavioral features
    # --------------------------------

    snapshot["onboarding_clicks"] = (
        snapshot["clicks_w1"]
    )

    snapshot["onboarding_active_days"] = (
        snapshot["active_days_w1"]
    )

    snapshot["latest_week_clicks"] = (
        click_array[:, -1]
    )

    if checkpoint_week >= 2:

        snapshot["previous_week_clicks"] = (
            click_array[:, -2]
        )

    else:

        snapshot["previous_week_clicks"] = 0

    # Weekly click change
    snapshot["click_change"] = (
        snapshot["latest_week_clicks"] -
        snapshot["previous_week_clicks"]
    )

    snapshot["click_change_rate"] = (
        snapshot["click_change"] /
        (snapshot["previous_week_clicks"] + 1)
    )

    # Weekly statistics
    snapshot["weekly_clicks_mean"] = (
        click_array.mean(axis=1)
    )

    snapshot["weekly_clicks_std"] = (
        click_array.std(axis=1)
    )

    snapshot["weekly_clicks_cv"] = (
        snapshot["weekly_clicks_std"] /
        (snapshot["weekly_clicks_mean"] + 1)
    )

    # Active weeks
    snapshot["active_weeks"] = (
        (click_array > 0).sum(axis=1)
    )

    snapshot["weekly_active_days_mean"] = (
        day_array.mean(axis=1)
    )

    # Decline streak
    snapshot["decline_streak"] = np.array([
        calculate_decline_streak(row)
        for row in click_array
    ])

    # Recovery signals
    recovery_results = [
        calculate_recovery(row)
        for row in click_array
    ]

    snapshot["recovery_signal"] = [
        result[0]
        for result in recovery_results
    ]

    snapshot["recovery_ratio"] = [
        result[1]
        for result in recovery_results
    ]

    # --------------------------------
    # Checkpoint information
    # --------------------------------

    snapshot["checkpoint_week"] = checkpoint_week
    snapshot["checkpoint_day"] = cutoff_day

    all_snapshots.append(snapshot)

# --------------------------------
# 9. Combine all checkpoints
# --------------------------------

final_features = pd.concat(
    all_snapshots,
    ignore_index=True
)

# --------------------------------
# 10. Data validation
# --------------------------------

assert not final_features.duplicated(
    keys + ["checkpoint_week"]
).any(), (
    "Duplicate checkpoint records found!"
)

assert final_features["checkpoint_week"].isin(
    [2, 4, 6, 8]
).all()

# Verify future weekly columns are zero
for checkpoint_week in checkpoints:

    week_data = final_features.loc[
        final_features["checkpoint_week"] == checkpoint_week
    ]

    for future_week in range(checkpoint_week + 1, 9):

        assert (
            week_data[f"clicks_w{future_week}"] == 0
        ).all(), (
            f"Future leakage detected in clicks_w{future_week}"
        )

        assert (
            week_data[f"active_days_w{future_week}"] == 0
        ).all(), (
            f"Future leakage detected in active_days_w{future_week}"
        )

print("\nFuture activity leakage checks passed!")

# --------------------------------
# 11. Save processed dataset
# --------------------------------

output_path = (
    OUTPUT_DIR / "early_warning_features.csv"
)

final_features.to_csv(
    output_path,
    index=False
)

print("\nAdvanced feature engineering completed!")

print("Final shape:", final_features.shape)

print("\nTarget distribution:")
print(
    final_features["target_withdrawn"].value_counts()
)

print("\nCheckpoint distribution:")
print(
    final_features["checkpoint_week"]
    .value_counts()
    .sort_index()
)

print("\nTotal columns:", len(final_features.columns))

print("\nSaved to:", output_path)
