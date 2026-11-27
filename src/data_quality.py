import pandas as pd
from data_pipeline import load_data


def assess_data_quality(df):

    print("=" * 60)
    print("CUSTOMER CHURN - DATA QUALITY ASSESSMENT")
    print("=" * 60)

    # 1. Check standard missing values
    missing_count = df.isna().sum()

    missing_summary = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percentage": (
            missing_count / len(df) * 100
        ).round(2)
    })

    print("\n1. MISSING VALUE ASSESSMENT")
    print("-" * 60)
    print(missing_summary.to_string())

    # 2. Check empty strings and whitespace-only values
    blank_counts = {}

    for col in df.select_dtypes(include=["object", "string"]).columns:

        blank_counts[col] = int(
            df[col].astype("string")
            .str.strip()
            .eq("")
            .sum()
        )

    blank_summary = pd.DataFrame({
        "Blank_Count": pd.Series(blank_counts)
    })

    print("\n2. HIDDEN BLANK VALUE ASSESSMENT")
    print("-" * 60)
    print(blank_summary.to_string())

    # 3. Check duplicate records
    duplicate_rows = df.duplicated().sum()

    # 4. Check duplicate customer identifiers
    duplicate_ids = df["customerID"].duplicated().sum()

    print("\n3. DUPLICATE ASSESSMENT")
    print("-" * 60)

    print(f"Total Records           : {len(df):,}")
    print(f"Duplicate Rows          : {duplicate_rows:,}")
    print(f"Duplicate Customer IDs  : {duplicate_ids:,}")
    print(f"Unique Customer IDs     : {df['customerID'].nunique():,}")

    # 5. Investigate non-numeric TotalCharges values
    total_charges_numeric = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    invalid_charges = (
        total_charges_numeric.isna()
        & df["TotalCharges"].notna()
    )

    print("\n4. TOTALCHARGES VALIDATION")
    print("-" * 60)

    print(f"Original Data Type      : {df['TotalCharges'].dtype}")
    print(f"Non-numeric Values      : {invalid_charges.sum():,}")

    # Investigate tenure for affected records
    # Display only aggregated information
    if invalid_charges.any():

        print("\nTenure Distribution for Invalid TotalCharges:")

        print(
            df.loc[invalid_charges, "tenure"]
            .value_counts()
            .sort_index()
            .to_string()
        )

    # 6. Display overall quality summary
    print("\n5. DATA QUALITY SUMMARY")
    print("-" * 60)

    print(f"Standard Missing Values : {missing_count.sum():,}")
    print(f"Hidden Blank Values     : {sum(blank_counts.values()):,}")
    print(f"Duplicate Rows          : {duplicate_rows:,}")
    print(f"Duplicate Customer IDs  : {duplicate_ids:,}")
    print(f"Invalid TotalCharges    : {invalid_charges.sum():,}")

    print("\nAssessment Status: COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    # Load original dataset using reusable ingestion function
    df = load_data()

    # Perform data quality assessment
    assess_data_quality(df)