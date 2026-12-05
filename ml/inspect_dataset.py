
from pathlib import Path
import pandas as pd

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset paths
DATA_DIR = PROJECT_ROOT / "data" / "raw"

files = {
    "studentInfo": DATA_DIR / "studentInfo.csv",
    "studentVle": DATA_DIR / "studentVle.csv",
    "studentRegistration": DATA_DIR / "studentRegistration.csv"
}

# Check whether files exist
for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

# Load datasets
student_info = pd.read_csv(files["studentInfo"])
student_vle = pd.read_csv(files["studentVle"])
student_registration = pd.read_csv(files["studentRegistration"])

datasets = {
    "studentInfo": student_info,
    "studentVle": student_vle,
    "studentRegistration": student_registration
}

# Explore each dataset
for name, df in datasets.items():

    print("\n" + "=" * 60)
    print(f"DATASET: {name}")
    print("=" * 60)

    print("\nShape (rows, columns):")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

# Target distribution
print("\n" + "=" * 60)
print("TARGET DISTRIBUTION: final_result")
print("=" * 60)

print(student_info["final_result"].value_counts(dropna=False))

print("\nTarget percentages:")
print(
    student_info["final_result"]
    .value_counts(normalize=True, dropna=False)
    .mul(100)
    .round(2)
)
