from data_pipeline import load_data


# Define expected categorical values based on dataset schema
EXPECTED_CATEGORIES = {

    "gender": {"Male", "Female"},

    "SeniorCitizen": {0, 1},

    "Partner": {"Yes", "No"},

    "Dependents": {"Yes", "No"},

    "PhoneService": {"Yes", "No"},

    "MultipleLines": {
        "Yes", "No", "No phone service"
    },

    "InternetService": {
        "DSL", "Fiber optic", "No"
    },

    "OnlineSecurity": {
        "Yes", "No", "No internet service"
    },

    "OnlineBackup": {
        "Yes", "No", "No internet service"
    },

    "DeviceProtection": {
        "Yes", "No", "No internet service"
    },

    "TechSupport": {
        "Yes", "No", "No internet service"
    },

    "StreamingTV": {
        "Yes", "No", "No internet service"
    },

    "StreamingMovies": {
        "Yes", "No", "No internet service"
    },

    "Contract": {
        "Month-to-month", "One year", "Two year"
    },

    "PaperlessBilling": {"Yes", "No"},

    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    },

    "Churn": {"Yes", "No"}
}


def validate_categories(df):

    print("=" * 60)
    print("CUSTOMER CHURN - SCHEMA VALIDATION")
    print("=" * 60)

    passed = 0
    failed = 0
    total_invalid_records = 0

    # 1. Validate categorical domains
    print("\n1. CATEGORICAL VALUE VALIDATION")
    print("-" * 60)

    for column, expected_values in EXPECTED_CATEGORIES.items():

        # Check whether the required column exists
        if column not in df.columns:

            print(f"{column}: FAIL - Missing column")
            failed += 1
            continue

        # Identify actual categories
        actual_values = set(df[column].dropna().unique())

        # Identify unexpected categories
        unexpected_values = actual_values - expected_values

        # Count records containing invalid values
        invalid_count = int(
            (~df[column].isin(expected_values)).sum()
        )

        total_invalid_records += invalid_count

        print(f"\nColumn: {column}")
        print(f"Data Type: {df[column].dtype}")
        print(f"Unique Categories: {len(actual_values)}")
        print(f"Invalid Records: {invalid_count}")

        # Display aggregate category distribution
        print(df[column].value_counts().to_string())

        if invalid_count == 0:

            print("Validation: PASS")
            passed += 1

        else:

            # Avoid printing unexpected raw values
            print(
                f"Unexpected Category Count: "
                f"{len(unexpected_values)}"
            )

            print("Validation: FAIL")
            failed += 1

    # 2. Validate numerical data types
    print("\n2. NUMERICAL DATA TYPE VALIDATION")
    print("-" * 60)

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numerical_columns:

        print(f"{column:<20}: {df[column].dtype}")

    # 3. Display validation summary
    print("\n3. SCHEMA VALIDATION SUMMARY")
    print("-" * 60)

    print(f"Categorical Columns Tested : {len(EXPECTED_CATEGORIES)}")
    print(f"Passed                     : {passed}")
    print(f"Failed                     : {failed}")
    print(f"Invalid Categorical Values : {total_invalid_records}")

    if failed == 0:

        print("Categorical Schema Status  : PASS")

    else:

        print("Categorical Schema Status  : FAIL")

    print("=" * 60)


if __name__ == "__main__":

    # Load the original dataset
    df = load_data()

    # Validate categorical schema
    validate_categories(df)