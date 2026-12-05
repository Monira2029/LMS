
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import f1_score, roc_auc_score

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

N_BOOTSTRAPS = 1000
RANDOM_STATE = 42

TEST_PATH = "data/processed/advanced_test_data.csv"
MODEL_PATH = "ml/models/learnmate_fair_comparison.joblib"
OUTPUT_PATH = "ml/results/bootstrap_comparison.csv"

# --------------------------------------------------
# 2. Load data and models
# --------------------------------------------------

test_df = pd.read_csv(TEST_PATH)
artifact = joblib.load(MODEL_PATH)

baseline_artifact = artifact["Baseline_Random Forest"]
advanced_artifact = artifact["Advanced_Random Forest"]

baseline_model = baseline_artifact["model"]
advanced_model = advanced_artifact["model"]

baseline_threshold = baseline_artifact["threshold"]
advanced_threshold = advanced_artifact["threshold"]

baseline_features = baseline_artifact["feature_columns"]
advanced_features = advanced_artifact["feature_columns"]

print("Test dataset:", test_df.shape)
print("Unique students:", test_df["id_student"].nunique())

# --------------------------------------------------
# 3. Generate predictions on the fixed test set
# --------------------------------------------------

y_true = test_df["target_withdrawn"].to_numpy()

baseline_X = test_df[baseline_features]
advanced_X = test_df[advanced_features]

baseline_prob = baseline_model.predict_proba(baseline_X)[:, 1]
advanced_prob = advanced_model.predict_proba(advanced_X)[:, 1]

baseline_pred = (
    baseline_prob >= baseline_threshold
).astype(int)

advanced_pred = (
    advanced_prob >= advanced_threshold
).astype(int)

print("\nModel thresholds:")
print("Baseline RF:", baseline_threshold)
print("Advanced RF:", advanced_threshold)

# --------------------------------------------------
# 4. Create student-level clusters
# --------------------------------------------------

student_groups = test_df.groupby(
    "id_student", sort=False
).indices

student_ids = np.array(list(student_groups.keys()))

rng = np.random.default_rng(RANDOM_STATE)

print("\nBootstrap sampling students:", len(student_ids))

# --------------------------------------------------
# 5. Original test metrics
# --------------------------------------------------

original_metrics = {
    "Baseline_RF_F1": f1_score(
        y_true, baseline_pred, zero_division=0
    ),
    "Advanced_RF_F1": f1_score(
        y_true, advanced_pred, zero_division=0
    ),
    "Baseline_RF_ROC_AUC": roc_auc_score(
        y_true, baseline_prob
    ),
    "Advanced_RF_ROC_AUC": roc_auc_score(
        y_true, advanced_prob
    )
}

original_metrics["F1_Difference"] = (
    original_metrics["Advanced_RF_F1"]
    - original_metrics["Baseline_RF_F1"]
)

original_metrics["ROC_AUC_Difference"] = (
    original_metrics["Advanced_RF_ROC_AUC"]
    - original_metrics["Baseline_RF_ROC_AUC"]
)

print("\nOriginal test metrics:")
for name, value in original_metrics.items():
    print(f"{name}: {value:.6f}")

# --------------------------------------------------
# 6. Student-level cluster bootstrap
# --------------------------------------------------

bootstrap_results = []

for iteration in range(N_BOOTSTRAPS):

    # Sample students with replacement
    sampled_students = rng.choice(
        student_ids,
        size=len(student_ids),
        replace=True
    )

    # Keep every checkpoint row for each sampled student.
    # Repeated student selections are repeated as clusters.
    sampled_indices = np.concatenate([
        student_groups[student_id]
        for student_id in sampled_students
    ])

    y_boot = y_true[sampled_indices]

    baseline_pred_boot = baseline_pred[sampled_indices]
    advanced_pred_boot = advanced_pred[sampled_indices]

    baseline_prob_boot = baseline_prob[sampled_indices]
    advanced_prob_boot = advanced_prob[sampled_indices]

    # F1 scores
    baseline_f1 = f1_score(
        y_boot, baseline_pred_boot, zero_division=0
    )

    advanced_f1 = f1_score(
        y_boot, advanced_pred_boot, zero_division=0
    )

    # ROC-AUC scores
    baseline_auc = roc_auc_score(
        y_boot, baseline_prob_boot
    )

    advanced_auc = roc_auc_score(
        y_boot, advanced_prob_boot
    )

    bootstrap_results.append({
        "Baseline_RF_F1": baseline_f1,
        "Advanced_RF_F1": advanced_f1,
        "F1_Difference": advanced_f1 - baseline_f1,
        "Baseline_RF_ROC_AUC": baseline_auc,
        "Advanced_RF_ROC_AUC": advanced_auc,
        "ROC_AUC_Difference": advanced_auc - baseline_auc
    })

    if (iteration + 1) % 100 == 0:
        print(
            f"Completed {iteration + 1}/{N_BOOTSTRAPS}"
        )

bootstrap_df = pd.DataFrame(bootstrap_results)

# --------------------------------------------------
# 7. Calculate 95% confidence intervals
# --------------------------------------------------

summary_rows = []

for metric in bootstrap_df.columns:

    lower = bootstrap_df[metric].quantile(0.025)
    upper = bootstrap_df[metric].quantile(0.975)

    summary_rows.append({
        "Metric": metric,
        "Original_Test_Value": original_metrics[metric],
        "CI_95_Lower": lower,
        "CI_95_Upper": upper
    })

summary_df = pd.DataFrame(summary_rows)

# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

summary_df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 65)
print("STUDENT-LEVEL BOOTSTRAP RESULTS")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nSaved:", OUTPUT_PATH)
print("\nBootstrap analysis completed!")
