
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "learnmate_final_models.joblib"
)

artifact = joblib.load(MODEL_PATH)

print("ARTIFACT TYPE:", type(artifact))
print("\nARTIFACT CONTENTS")

if isinstance(artifact, dict):

    for key, value in artifact.items():

        print(f"\nKey: {key}")
        print("Type:", type(value))

        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                print(
                    f"  {sub_key}: {type(sub_value)}"
                )

        elif hasattr(value, "predict_proba"):
            print("  Supports predict_proba: YES")

else:
    print(artifact)

print("\nFEATURE COLUMNS:")
for column in artifact["feature_columns"]:
    print(column)