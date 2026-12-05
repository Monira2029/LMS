

from ml.predictor import FEATURE_COLUMNS, predict_student_risk
# Create a sample input using the exact training columns
sample_features = {}

for column in FEATURE_COLUMNS:

    if column == "gender":
        sample_features[column] = "M"

    elif column == "highest_education":
        sample_features[column] = "A Level or Equivalent"

    elif column == "age_band":
        sample_features[column] = "0-35"

    elif column in ["total_clicks", "active_days",
                    "first_activity_day", "last_activity_day",
                    "mean_clicks_per_active_day",
                    "activity_span_days",
                    "num_of_prev_attempts", "studied_credits"]:

        sample_features[column] = 10

    elif column == "checkpoint_week":
        sample_features[column] = 2

    else:
        sample_features[column] = 0


result = predict_student_risk(
    features=sample_features,
    checkpoint_week=2
)

print("\nLEARNMATE AI PREDICTION")
print("=" * 40)

for key, value in result.items():
    print(f"{key}: {value}")
