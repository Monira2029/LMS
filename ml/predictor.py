
from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "learnmate_final_models.joblib"
)

# Model availability
MODEL_AVAILABLE = MODEL_PATH.exists()

MODELS = {}
CHECKPOINT_CONFIGS = {}
FEATURE_COLUMNS = []
TARGET = None

# Load model only if artifact exists
if MODEL_AVAILABLE:
    try:
        artifact = joblib.load(MODEL_PATH)

        MODELS = artifact["models"]
        CHECKPOINT_CONFIGS = artifact["checkpoint_configs"]
        FEATURE_COLUMNS = artifact["feature_columns"]
        TARGET = artifact["target"]

        print("ML model loaded successfully.")

    except Exception as error:
        MODEL_AVAILABLE = False
        print(f"ML model could not be loaded: {error}")

else:
    print("ML model unavailable. Prediction feature is disabled.")


def predict_student_risk(features: dict, checkpoint_week: int):

    # Check model availability
    if not MODEL_AVAILABLE:
        raise RuntimeError(
            "Student risk prediction is temporarily unavailable. "
            "The trained ML model has not been deployed."
        )

    # Validate checkpoint
    if checkpoint_week not in CHECKPOINT_CONFIGS:
        raise ValueError(
            "Checkpoint must be 2, 4, 6, or 8"
        )

    # Get selected model and threshold
    model_name, threshold = CHECKPOINT_CONFIGS[
        checkpoint_week
    ]

    model = MODELS[model_name]

    # Validate required features
    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in features
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Prepare input
    input_df = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    # Predict probability
    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    # Apply threshold
    prediction = int(probability >= threshold)

    risk_category = (
        "At Risk" if prediction == 1 else "Low Risk"
    )

    return {
        "checkpoint_week": checkpoint_week,
        "model_used": model_name,
        "threshold": float(threshold),
        "withdrawal_probability": round(probability, 4),
        "prediction": prediction,
        "risk_category": risk_category
    }
