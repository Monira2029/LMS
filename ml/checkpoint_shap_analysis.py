
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

# --------------------------------
# 1. Paths
# --------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "ml" / "models" / "learnmate_advanced_models.joblib"

TEST_PATH = ROOT / "data" / "processed" / "advanced_test_data.csv"

OUTPUT_DIR = ROOT / "ml" / "results" / "checkpoint_shap"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 2. Load model and test data
# --------------------------------

print("Loading model and test data...")

artifact = joblib.load(MODEL_PATH)

model = artifact["models"]["Random Forest"]

feature_columns = artifact["feature_columns"]

test_df = pd.read_csv(TEST_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# --------------------------------
# 3. Prepare explainer
# --------------------------------

explainer = shap.TreeExplainer(classifier)

all_results = []

# --------------------------------
# 4. Analyze each checkpoint
# --------------------------------

for week in [2, 4, 6, 8]:

    print(f"\nAnalyzing Week {week}...")

    week_df = test_df[
        test_df["checkpoint_week"] == week
    ].copy()

    sample_size = min(300, len(week_df))

    sample_df = week_df.sample(
        n=sample_size,
        random_state=42
    )

    X_sample = sample_df[feature_columns]

    X_transformed = preprocessor.transform(
        X_sample
    )

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    X_transformed_df = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # --------------------------------
    # SHAP values
    # --------------------------------

    raw_values = explainer.shap_values(
        X_transformed_df
    )

    if isinstance(raw_values, list):

        shap_values = raw_values[1]

    else:

        shap_values = np.asarray(raw_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

        elif shap_values.ndim != 2:
            raise ValueError(
                f"Unexpected SHAP shape: {shap_values.shape}"
            )

    # --------------------------------
    # Feature importance
    # --------------------------------

    importance = np.abs(
        shap_values
    ).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": importance
    })

    importance_df = importance_df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    )

    # Save CSV
    csv_path = (
        OUTPUT_DIR /
        f"week_{week}_shap_importance.csv"
    )

    importance_df.to_csv(
        csv_path,
        index=False
    )

    # --------------------------------
    # Plot
    # --------------------------------

    plt.figure(figsize=(11, 8))

    shap.summary_plot(
        shap_values,
        X_transformed_df,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.title(
        f"SHAP Feature Importance - Week {week}"
    )

    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR /
        f"week_{week}_shap_plot.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------
    # Store top features
    # --------------------------------

    for rank, row in enumerate(
        importance_df.head(10).itertuples(index=False),
        start=1
    ):

        all_results.append({
            "Checkpoint": week,
            "Rank": rank,
            "Feature": row.Feature,
            "Mean_Absolute_SHAP": row.Mean_Absolute_SHAP
        })

    print("Saved:", csv_path)
    print("Saved:", plot_path)

# --------------------------------
# 5. Save combined results
# --------------------------------

combined_df = pd.DataFrame(all_results)

combined_path = (
    OUTPUT_DIR / "all_checkpoint_shap_results.csv"
)

combined_df.to_csv(
    combined_path,
    index=False
)

print("\nCheckpoint-wise SHAP completed!")

print(combined_df.to_string(index=False))

print("\nCombined results:", combined_path)
