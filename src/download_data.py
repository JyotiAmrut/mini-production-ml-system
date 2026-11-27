from pathlib import Path
import shutil
import kagglehub

# Define project root using a relative project structure
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define dataset source and filename
DATASET_HANDLE = "blastchar/telco-customer-churn"
FILE_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Define destination directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

destination = RAW_DATA_DIR / FILE_NAME

# Download only if the dataset is not already available
if destination.exists():

    print("Dataset already exists. Download skipped.")

else:

    print("Downloading dataset from Kaggle...")

    # Download public dataset
    dataset_path = Path(
        kagglehub.dataset_download(DATASET_HANDLE)
    )

    # Locate the required CSV file
    source_file = dataset_path / FILE_NAME

    if not source_file.is_file():
        raise FileNotFoundError(
            "Expected CSV file not found in downloaded dataset."
        )

    # Copy original CSV without modifying its contents
    shutil.copy2(source_file, destination)

    print("Dataset downloaded successfully.")

# Display dataset information without personal system paths
print("-" * 50)
print(f"Dataset source : {DATASET_HANDLE}")
print(f"File name      : {destination.name}")
print(f"Relative path  : {destination.relative_to(PROJECT_ROOT)}")
print(f"File size      : {destination.stat().st_size / 1024:.2f} KB")
print(f"File available : {destination.is_file()}")
print("-" * 50)