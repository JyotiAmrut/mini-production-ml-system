import pandas as pd
from sklearn.model_selection import train_test_split

from data_pipeline import PROJECT_ROOT
from data_cleaning import PROCESSED_DATA_PATH


# Define reproducibility parameters
RANDOM_STATE = 42
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def split_data(df):

    # First split: 70% training and 30% temporary data
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN]
    )

    # Second split: divide temporary data equally
    # into validation and test datasets
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df[TARGET_COLUMN]
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def validate_splits(df, train_df, val_df, test_df):

    # Extract customer identifiers for integrity checks
    train_ids = set(train_df[ID_COLUMN])
    val_ids = set(val_df[ID_COLUMN])
    test_ids = set(test_df[ID_COLUMN])

    # Check customer overlap across partitions
    train_val_overlap = len(train_ids & val_ids)
    train_test_overlap = len(train_ids & test_ids)
    val_test_overlap = len(val_ids & test_ids)

    print("\n1. DATA LEAKAGE VALIDATION")
    print("-" * 60)

    print(f"Train-Validation Overlap : {train_val_overlap}")
    print(f"Train-Test Overlap       : {train_test_overlap}")
    print(f"Validation-Test Overlap  : {val_test_overlap}")

    # Reject overlapping partitions
    if any([
        train_val_overlap,
        train_test_overlap,
        val_test_overlap
    ]):

        raise ValueError(
            "Customer overlap detected across partitions."
        )

    # Verify total record preservation
    total_records = (
        len(train_df)
        + len(val_df)
        + len(test_df)
    )

    if total_records != len(df):

        raise ValueError("Record count mismatch.")

    # Verify that every original customer is included
    if (
        train_ids | val_ids | test_ids
    ) != set(df[ID_COLUMN]):

        raise ValueError("Customer coverage mismatch.")

    print(f"Original Records         : {len(df):,}")
    print(f"Partitioned Records      : {total_records:,}")
    print("Customer Coverage        : COMPLETE")
    print("Partition Integrity      : PASS")


def prepare_features(df):

    # Exclude customer identifier and target from features
    X = df.drop(
        columns=[ID_COLUMN, TARGET_COLUMN]
    )

    # Extract target separately
    y = df[TARGET_COLUMN]

    return X, y


def display_split_summary(df, train_df, val_df, test_df):

    print("\n2. DATASET DISTRIBUTION")
    print("-" * 60)

    results = []

    datasets = {
        "Overall": df,
        "Train": train_df,
        "Validation": val_df,
        "Test": test_df
    }

    # Display aggregate partition statistics
    for name, data in datasets.items():

        churn_count = int(data[TARGET_COLUMN].sum())

        results.append({
            "Dataset": name,
            "Records": len(data),
            "Split_Pct": round(
                len(data) / len(df) * 100, 2
            ),
            "Non_Churn": len(data) - churn_count,
            "Churn": churn_count,
            "Churn_Pct": round(
                data[TARGET_COLUMN].mean() * 100, 2
            )
        })

    summary = pd.DataFrame(results)

    print(summary.to_string(index=False))


def save_splits(train_df, val_df, test_df):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    datasets = {
        "train": train_df,
        "validation": val_df,
        "test": test_df
    }

    print("\n3. FEATURE AND TARGET VALIDATION")
    print("-" * 60)

    for name, data in datasets.items():

        # Separate input features and target
        X, y = prepare_features(data)

        # Verify identifier exclusion
        if ID_COLUMN in X.columns:

            raise ValueError(
                "Customer identifier found in features."
            )

        # Verify target exclusion
        if TARGET_COLUMN in X.columns:

            raise ValueError(
                "Target leakage detected in features."
            )

        print(
            f"{name.capitalize():<12} "
            f"X: {X.shape}, y: {y.shape}"
        )

        # Save features and target separately
        X.to_csv(
            OUTPUT_DIR / f"X_{name}.csv",
            index=False
        )

        y.to_csv(
            OUTPUT_DIR / f"y_{name}.csv",
            index=False
        )

    print("\nCustomer ID Excluded : YES")
    print("Target Excluded      : YES")
    print("Feature Count        : 19")


if __name__ == "__main__":

    print("=" * 60)
    print("CUSTOMER CHURN - DATA PARTITIONING")
    print("=" * 60)

    # Load cleaned dataset
    df = pd.read_csv(PROCESSED_DATA_PATH)

    # Create stratified partitions
    train_df, val_df, test_df = split_data(df)

    # Validate partition integrity
    validate_splits(
        df, train_df, val_df, test_df
    )

    # Display aggregate split distribution
    display_split_summary(
        df, train_df, val_df, test_df
    )

    # Save feature and target datasets locally
    save_splits(
        train_df, val_df, test_df
    )

    print("\n4. PARTITION CONFIGURATION")
    print("-" * 60)

    print("Split Method : Stratified Random Sampling")
    print(f"Random Seed  : {RANDOM_STATE}")
    print("Train Ratio  : 70%")
    print("Val Ratio    : 15%")
    print("Test Ratio   : 15%")

    print("\nData Partitioning Status: SUCCESS")
    print("=" * 60)