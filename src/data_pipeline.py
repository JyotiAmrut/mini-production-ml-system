from pathlib import Path
import pandas as pd


# Define project root and dataset location
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)


# Function to load the raw dataset
def load_data(file_path=RAW_DATA_PATH):

    file_path = Path(file_path)

    # Verify that the dataset exists
    if not file_path.is_file():
        raise FileNotFoundError(
            "Dataset not found. Run src/download_data.py first."
        )

    # Load the original CSV file
    df = pd.read_csv(file_path)

    # Validate that the dataset is not empty
    if df.empty:
        raise ValueError("The dataset is empty.")

    # Validate mandatory columns
    required_columns = ["customerID", "Churn"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    return df


# Function to display basic dataset information
def display_data_summary(df):

    print("=" * 60)
    print("CUSTOMER CHURN - DATA INGESTION")
    print("=" * 60)

    print(f"Total Records : {df.shape[0]:,}")
    print(f"Total Columns : {df.shape[1]}")
    print(
        f"Memory Usage  : "
        f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    )

    # Display column names and data types
    print("\nCOLUMN DETAILS")
    print("-" * 60)

    column_summary = pd.DataFrame({
        "Column": df.columns,
        "Data_Type": df.dtypes.astype(str).values
    })

    print(column_summary.to_string(index=False))

    # Display target variable distribution
    print("\nTARGET DISTRIBUTION")
    print("-" * 60)

    target_summary = pd.DataFrame({
        "Count": df["Churn"].value_counts(dropna=False),
        "Percentage": (
            df["Churn"]
            .value_counts(normalize=True, dropna=False)
            .mul(100)
            .round(2)
        )
    })

    print(target_summary.to_string())

    print("\nIngestion Status: SUCCESS")
    print("=" * 60)


# Execute only when running this script directly
if __name__ == "__main__":

    df = load_data()

    display_data_summary(df)