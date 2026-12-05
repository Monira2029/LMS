
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# 1. Paths
# --------------------------------

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "ml" / "models" / "learnmate_advanced_models.joblib"

SHAP_PATH = ROOT / "ml" / "results" / "shap_values.csv"

OUTPUT_DIR = ROOT / "ml" / "results"
PLOT_DIR = OUTPUT_DIR / "shap_plots"

# --------------------------------
# 2. Load data
# --------------------------------

print("Loading SHAP values...")

artifact = joblib.load(MODEL_PATH)

shap_df = pd.read_csv(SHAP_PATH)

feature_columns = artifact["feature_columns"]

categorical_features = artifact["categorical_features"]

# --------------------------------
# 3. Group encoded features
# --------------------------------

grouped_values = {}

for original_feature in feature_columns:

    if original_feature in categorical_features:

        prefix = f"categorical__{original_feature}_"

        matching_columns = [
            col for col in shap_df.columns
            if col.startswith(prefix)
        ]

    else:

        transformed_name = f"numeric__{original_feature}"

        matching_columns = (
            [transformed_name]
            if transformed_name in shap_df.columns
            else []
        )

    if not matching_columns:
        continue

    # Sum encoded SHAP contributions per sample.
    # Then calculate mean absolute grouped contribution.
    grouped_contribution = (
        shap_df[matching_columns].sum(axis=1)
    )

    grouped_values[original_feature] = (
        grouped_contribution.abs().mean()
    )

# --------------------------------
# 4. Create importance table
# --------------------------------

importance_df = pd.DataFrame({
    "Feature": list(grouped_values.keys()),
    "Mean_Absolute_Grouped_SHAP": list(
        grouped_values.values()
    )
})

importance_df = importance_df.sort_values(
    "Mean_Absolute_Grouped_SHAP",
    ascending=False
).reset_index(drop=True)

importance_df.insert(
    0,
    "Rank",
    range(1, len(importance_df) + 1)
)

# --------------------------------
# 5. Save results
# --------------------------------

output_path = (
    OUTPUT_DIR / "grouped_shap_importance.csv"
)

importance_df.to_csv(
    output_path,
    index=False
)

print("\nGrouped SHAP Feature Importance:")

print(
    importance_df.to_string(index=False)
)

# --------------------------------
# 6. Create plot
# --------------------------------

top_features = importance_df.head(20).sort_values(
    "Mean_Absolute_Grouped_SHAP"
)

plt.figure(figsize=(11, 8))

plt.barh(
    top_features["Feature"],
    top_features["Mean_Absolute_Grouped_SHAP"]
)

plt.xlabel("Mean Absolute Grouped SHAP Value")
plt.ylabel("Original Feature")

plt.title(
    "Grouped SHAP Feature Importance"
)

plt.tight_layout()

plot_path = (
    PLOT_DIR / "grouped_shap_importance.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------
# 7. Final output
# --------------------------------

print("\nGrouped SHAP analysis completed!")

print("CSV:", output_path)
print("Plot:", plot_path)
