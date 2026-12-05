
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# --------------------------------
# 1. Project paths
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ml" / "models"
RESULT_DIR = PROJECT_ROOT / "ml" / "results"
PLOT_DIR = RESULT_DIR / "shap_plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    MODEL_DIR / "learnmate_advanced_models.joblib"
)

TEST_PATH = (
    DATA_DIR / "advanced_test_data.csv"
)

# --------------------------------
# 2. Load model and test data
# --------------------------------

print("Loading advanced model...")

artifact = joblib.load(MODEL_PATH)

rf_model = artifact["models"]["Random Forest"]

feature_columns = artifact["feature_columns"]

print("Loading test data...")

test_df = pd.read_csv(TEST_PATH)

X_test = test_df[feature_columns].copy()

print("Test dataset shape:", X_test.shape)

# --------------------------------
# 3. Select test sample
# --------------------------------

# Use a manageable sample for SHAP
sample_size = min(500, len(X_test))

X_sample = X_test.sample(
    n=sample_size,
    random_state=42
)

print("SHAP sample size:", len(X_sample))

# --------------------------------
# 4. Transform test data
# --------------------------------

print("\nTransforming test features...")

preprocessor = rf_model.named_steps["preprocessor"]

classifier = rf_model.named_steps["classifier"]

X_transformed = preprocessor.transform(X_sample)

# Convert sparse matrix to dense if necessary
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = (
    preprocessor.get_feature_names_out()
)

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names,
    index=X_sample.index
)

print(
    "Transformed feature shape:",
    X_transformed_df.shape
)

# --------------------------------
# 5. Create SHAP explainer
# --------------------------------

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(classifier)

# --------------------------------
# 6. Calculate SHAP values
# --------------------------------

print("Calculating SHAP values...")

raw_shap_values = explainer.shap_values(
    X_transformed_df
)

# Handle different SHAP versions
if isinstance(raw_shap_values, list):

    # Older SHAP versions
    shap_values = raw_shap_values[1]

else:

    shap_values = np.asarray(raw_shap_values)

    if shap_values.ndim == 3:

        # Newer SHAP versions:
        # samples x features x classes
        shap_values = shap_values[:, :, 1]

    elif shap_values.ndim != 2:

        raise ValueError(
            f"Unexpected SHAP shape: {shap_values.shape}"
        )

print("SHAP values shape:", shap_values.shape)

# --------------------------------
# 7. Calculate feature importance
# --------------------------------

print("\nCalculating global feature importance...")

importance = np.abs(
    shap_values
).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance_path = (
    RESULT_DIR / "shap_feature_importance.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

print("\nTop 20 Important Features:")

print(
    importance_df.head(20).to_string(index=False)
)

# --------------------------------
# 8. SHAP Bar Plot
# --------------------------------

print("\nGenerating SHAP bar plot...")

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_transformed_df,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title(
    "SHAP Global Feature Importance",
    fontsize=14
)

plt.tight_layout()

bar_path = (
    PLOT_DIR / "shap_feature_importance.png"
)

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------
# 9. SHAP Beeswarm Plot
# --------------------------------

print("Generating SHAP beeswarm plot...")

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_transformed_df,
    max_display=20,
    show=False
)

plt.title(
    "SHAP Feature Impact Summary",
    fontsize=14
)

plt.tight_layout()

beeswarm_path = (
    PLOT_DIR / "shap_beeswarm.png"
)

plt.savefig(
    beeswarm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------
# 10. Save SHAP values
# --------------------------------

shap_values_df = pd.DataFrame(
    shap_values,
    columns=feature_names,
    index=X_sample.index
)

shap_values_path = (
    RESULT_DIR / "shap_values.csv"
)

shap_values_df.to_csv(
    shap_values_path,
    index=False
)

# --------------------------------
# 11. Final output
# --------------------------------

print("\n" + "=" * 55)
print("SHAP EXPLANATION COMPLETED!")
print("=" * 55)

print("\nSaved files:")

print("Feature importance:", importance_path)
print("SHAP bar plot:", bar_path)
print("SHAP beeswarm:", beeswarm_path)
print("SHAP values:", shap_values_path)
