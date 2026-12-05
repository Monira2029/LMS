
import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TEST_PATH = "data/processed/advanced_test_data.csv"

MODEL_PATH = "ml/models/learnmate_fair_comparison.joblib"

RESULT_DIR = "ml/results/calibration"

os.makedirs(RESULT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Load test data and models
# --------------------------------------------------

test_df = pd.read_csv(TEST_PATH)

artifact = joblib.load(MODEL_PATH)

baseline_artifact = artifact["Baseline_Random Forest"]
advanced_artifact = artifact["Advanced_Random Forest"]

baseline_model = baseline_artifact["model"]
advanced_model = advanced_artifact["model"]

baseline_features = baseline_artifact["feature_columns"]
advanced_features = advanced_artifact["feature_columns"]

y_true = test_df["target_withdrawn"].to_numpy()

# --------------------------------------------------
# 3. Generate probability predictions
# --------------------------------------------------

baseline_prob = baseline_model.predict_proba(
    test_df[baseline_features]
)[:, 1]

advanced_prob = advanced_model.predict_proba(
    test_df[advanced_features]
)[:, 1]

# --------------------------------------------------
# 4. Brier Score
# --------------------------------------------------

baseline_brier = brier_score_loss(
    y_true, baseline_prob
)

advanced_brier = brier_score_loss(
    y_true, advanced_prob
)

# Lower Brier Score is better.

# --------------------------------------------------
# 5. Expected Calibration Error (ECE)
# --------------------------------------------------

def calculate_ece(y_true, probabilities, n_bins=10):

    bin_edges = np.linspace(0, 1, n_bins + 1)

    ece = 0.0

    for i in range(n_bins):

        if i == n_bins - 1:
            mask = (
                (probabilities >= bin_edges[i]) &
                (probabilities <= bin_edges[i + 1])
            )
        else:
            mask = (
                (probabilities >= bin_edges[i]) &
                (probabilities < bin_edges[i + 1])
            )

        if np.sum(mask) == 0:
            continue

        avg_confidence = np.mean(probabilities[mask])
        avg_accuracy = np.mean(y_true[mask])

        bin_weight = np.mean(mask)

        ece += bin_weight * abs(
            avg_accuracy - avg_confidence
        )

    return ece


baseline_ece = calculate_ece(
    y_true, baseline_prob
)

advanced_ece = calculate_ece(
    y_true, advanced_prob
)

# --------------------------------------------------
# 6. Calibration Curves
# --------------------------------------------------

baseline_fraction, baseline_mean = calibration_curve(
    y_true,
    baseline_prob,
    n_bins=10,
    strategy="uniform"
)

advanced_fraction, advanced_mean = calibration_curve(
    y_true,
    advanced_prob,
    n_bins=10,
    strategy="uniform"
)

plt.figure(figsize=(8, 6))

plt.plot(
    baseline_mean,
    baseline_fraction,
    marker="o",
    label="Baseline Random Forest"
)

plt.plot(
    advanced_mean,
    advanced_fraction,
    marker="s",
    label="Advanced Random Forest"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Withdrawal Rate")

plt.title("Model Calibration Comparison")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/calibration_curve.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 7. Save numerical results
# --------------------------------------------------

results = pd.DataFrame([
    {
        "Model": "Baseline Random Forest",
        "Brier_Score": baseline_brier,
        "ECE": baseline_ece
    },
    {
        "Model": "Advanced Random Forest",
        "Brier_Score": advanced_brier,
        "ECE": advanced_ece
    }
])

results.to_csv(
    f"{RESULT_DIR}/calibration_results.csv",
    index=False
)

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nMODEL CALIBRATION RESULTS")
print("=" * 55)

print(results.to_string(index=False))

print("\nSaved files:")
print(f"{RESULT_DIR}/calibration_results.csv")
print(f"{RESULT_DIR}/calibration_curve.png")

print("\nCalibration analysis completed!")
