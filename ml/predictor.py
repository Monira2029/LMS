
from pathlib import Path
import os
import joblib
import pandas as pd
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "ml" / "models" / "learnmate_final_models.joblib"
)

# Download model from Hugging Face if not available locally
def download_model():
    if MODEL_PATH.exists():
        return MODEL_PATH

    repo_id = os.getenv("HF_REPO_ID")
    token = os.getenv("HF_TOKEN")

    if not repo_id:
        raise RuntimeError("HF_REPO_ID is not configured.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename="learnmate_final_models.joblib",
        repo_type="model",
        token=token
    )

    return Path(downloaded_path)


MODELS = {}
CHECKPOINT_CONFIGS = {}
FEATURE_COLUMNS = []
TARGET = None
MODEL_AVAILABLE = False

try:
    model_file = download_model()
    artifact = joblib.load(model_file)

    MODELS = artifact["models"]
    CHECKPOINT_CONFIGS = artifact["checkpoint_configs"]
    FEATURE_COLUMNS = artifact["feature_columns"]
    TARGET = artifact["target"]

    MODEL_AVAILABLE = True
    print("ML model loaded successfully.")

except Exception as error:
    print(f"ML model unavailable: {error}")


def predict_student_risk(features: dict, checkpoint_week: int):

    if not MODEL_AVAILABLE:
        raise RuntimeError(
            "Student risk prediction is temporarily unavailable."
        )

    if checkpoint_week not in CHECKPOINT_CONFIGS:
        raise ValueError("Checkpoint must be 2, 4, 6, or 8")

    model_name, threshold = CHECKPOINT_CONFIGS[checkpoint_week]
    model = MODELS[model_name]

    missing_features = [
        column for column in FEATURE_COLUMNS
        if column not in features
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    input_df = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= threshold)

    return {
        "checkpoint_week": checkpoint_week,
        "model_used": model_name,
        "threshold": float(threshold),
        "withdrawal_probability": round(probability, 4),
        "prediction": prediction,
        "risk_category": "At Risk" if prediction else "Low Risk"
    }
