import numpy as np
import pandas as pd

from data_pipeline import load_data, PROJECT_ROOT


# Define cleaned dataset location
PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telco_churn_cleaned.csv"
)


def clean_features(df):

    # Create a copy to preserve original data
    data = df.copy()

    # Identify blank TotalCharges values
    blank_charges = (
        data["TotalCharges"]
        .astype("string")
        .str.strip()
        .eq("")
        .fillna(False)
    )

    # Convert TotalCharges to numeric
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    ).astype("float64")

    # Apply deterministic business rule:
    # Blank accumulated charges with zero tenure
    # are assumed to represent zero charges
    remediation_mask = (
        blank_charges
        & data["tenure"].eq(0)
    )

    data.loc[
        remediation_mask, "TotalCharges"
    ] = 0.0

    # Reject unresolved missing or invalid charges
    if data["TotalCharges"].isna().any():

        raise ValueError(
            "Unresolved missing or invalid TotalCharges."
        )

    # Reject negative or infinite numerical values
    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numerical_columns:

        if not np.isfinite(data[column]).all():

            raise ValueError(
                f"Invalid numerical values in {column}."
            )

        if data[column].lt(0).any():

            raise ValueError(
                f"Negative values found in {column}."
            )

    return data


def clean_data(df):

    # Apply reusable feature cleaning
    data = clean_features(df)

    # Validate target labels before encoding
    if not data["Churn"].isin(["Yes", "No"]).all():

        raise ValueError("Invalid target labels detected.")

    # Encode binary target variable
    data["Churn"] = (
        data["Churn"]
        .map({"No": 0, "Yes": 1})
        .astype("int64")
    )

    # Validate record preservation
    if len(data) != len(df):

        raise ValueError(
            "Unexpected change in record count."
        )

    # Validate duplicate records
    if data.duplicated().any():

        raise ValueError(
            "Duplicate records detected."
        )

    # Validate customer identifier uniqueness
    if (
        data["customerID"].isna().any()
        or data["customerID"].duplicated().any()
    ):

        raise ValueError(
            "Missing or duplicate customer identifiers."
        )

    # Validate remaining missing values
    if data.isna().any().any():

        raise ValueError(
            "Missing values remain after cleaning."
        )

    return data


def display_cleaning_summary(raw_df, cleaned_df):

    print("=" * 60)
    print("CUSTOMER CHURN - DATA CLEANING")
    print("=" * 60)

    # Calculate number of remediated records
    remediated_count = int(
        (
            raw_df["TotalCharges"]
            .astype("string")
            .str.strip()
            .eq("")
            .fillna(False)
            & raw_df["tenure"].eq(0)
        ).sum()
    )

    print("\n1. RECORD COUNT VALIDATION")
    print("-" * 60)

    print(f"Original Records : {len(raw_df):,}")
    print(f"Cleaned Records  : {len(cleaned_df):,}")
    print(
        f"Records Removed  : "
        f"{len(raw_df) - len(cleaned_df):,}"
    )

    print("\n2. DATA REMEDIATION SUMMARY")
    print("-" * 60)

    print(f"TotalCharges Remediated : {remediated_count}")
    print(f"Original Data Type      : {raw_df['TotalCharges'].dtype}")
    print(f"Cleaned Data Type       : {cleaned_df['TotalCharges'].dtype}")
    print(f"Missing Values          : {cleaned_df.isna().sum().sum()}")
    print(f"Duplicate Records       : {cleaned_df.duplicated().sum()}")
    print(f"Duplicate Customer IDs  : {cleaned_df['customerID'].duplicated().sum()}")

    print("\n3. ENCODED TARGET DISTRIBUTION")
    print("-" * 60)

    target_summary = pd.DataFrame({
        "Count": cleaned_df["Churn"].value_counts(),
        "Percentage": (
            cleaned_df["Churn"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )
    })

    print(target_summary.sort_index().to_string())

    print("\nTarget Mapping: 0 = Non-Churn, 1 = Churn")

    print("\n4. CLEANED DATASET DETAILS")
    print("-" * 60)

    print(f"Total Records : {cleaned_df.shape[0]:,}")
    print(f"Total Columns : {cleaned_df.shape[1]}")

    print("\nCleaning Status: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":

    # Load original dataset
    raw_df = load_data()

    # Apply deterministic cleaning rules
    cleaned_df = clean_data(raw_df)

    # Create processed data directory
    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save cleaned dataset locally
    cleaned_df.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    # Display aggregated validation results
    display_cleaning_summary(raw_df, cleaned_df)

    # Display relative path only for privacy
    print(
        "\nCleaned Dataset Saved:",
        PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)
    )