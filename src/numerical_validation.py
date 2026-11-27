import numpy as np
import pandas as pd
from data_pipeline import load_data


def validate_numerical_features(df):

    print("=" * 60)
    print("CUSTOMER CHURN - NUMERICAL VALIDATION")
    print("=" * 60)

    # Create a temporary copy without modifying raw data
    data = df.copy()

    # Convert TotalCharges temporarily for validation
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    # 1. Validate numerical features
    print("\n1. NUMERICAL FEATURE VALIDATION")
    print("-" * 60)

    results = []

    for column in numerical_columns:

        values = data[column]

        results.append({
            "Feature": column,
            "Valid_Count": int(values.notna().sum()),
            "Missing": int(values.isna().sum()),
            "Negative": int((values < 0).sum()),
            "Zero": int((values == 0).sum()),
            "Infinite": int(np.isinf(values).sum())
        })

    summary = pd.DataFrame(results)

    print(summary.to_string(index=False))

    # 2. Validate business rules
    print("\n2. NUMERICAL BUSINESS RULE VALIDATION")
    print("-" * 60)

    business_checks = {

        "Negative tenure":
            data["tenure"] < 0,

        "Non-integer tenure":
            data["tenure"].mod(1).ne(0),

        "Negative monthly charges":
            data["MonthlyCharges"] < 0,

        "Negative total charges":
            data["TotalCharges"] < 0,

        "Missing total charges with positive tenure":
            data["TotalCharges"].isna()
            & data["tenure"].gt(0),

        "Positive total charges with zero tenure":
            data["TotalCharges"].gt(0)
            & data["tenure"].eq(0)
    }

    business_violations = 0

    for rule, condition in business_checks.items():

        count = int(condition.sum())
        business_violations += count

        print(f"{rule:<48}: {count}")

    # 3. Validate phone service consistency
    print("\n3. PHONE SERVICE CONSISTENCY")
    print("-" * 60)

    phone_inconsistency = (
        data["PhoneService"].eq("No")
        & data["MultipleLines"].ne("No phone service")
    ) | (
        data["PhoneService"].eq("Yes")
        & data["MultipleLines"].eq("No phone service")
    )

    phone_violations = int(phone_inconsistency.sum())

    print(f"Inconsistent phone service records: {phone_violations}")

    # 4. Validate internet service consistency
    print("\n4. INTERNET SERVICE CONSISTENCY")
    print("-" * 60)

    internet_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    internet_violations = 0

    for column in internet_features:

        inconsistent = (
            data["InternetService"].eq("No")
            & data[column].ne("No internet service")
        ) | (
            data["InternetService"].ne("No")
            & data[column].eq("No internet service")
        )

        count = int(inconsistent.sum())
        internet_violations += count

        print(f"{column:<25}: {count}")

    # 5. Display validation summary
    print("\n5. VALIDATION SUMMARY")
    print("-" * 60)

    print(f"Numerical Features Tested : {len(numerical_columns)}")
    print(f"Missing TotalCharges      : {data['TotalCharges'].isna().sum()}")
    print(f"Infinite Values           : {summary['Infinite'].sum()}")
    print(f"Business Rule Violations  : {business_violations}")
    print(f"Phone Service Violations  : {phone_violations}")
    print(f"Internet Rule Violations  : {internet_violations}")

    print("\nAssessment Status: COMPLETED")
    print("Original Dataset Modified: NO")
    print("=" * 60)


if __name__ == "__main__":

    # Load original dataset
    df = load_data()

    # Execute numerical and consistency checks
    validate_numerical_features(df)