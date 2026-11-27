import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer

from data_pipeline import PROJECT_ROOT


# Define processed data directory
DATA_DIR = PROJECT_ROOT / "data" / "processed"


# Define numerical features
NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# Define categorical features
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]


# Define complete input feature schema
EXPECTED_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)


def validate_feature_schema(X):

    # Identify missing and unexpected columns
    missing_columns = sorted(
        set(EXPECTED_FEATURES) - set(X.columns)
    )

    unexpected_columns = sorted(
        set(X.columns) - set(EXPECTED_FEATURES)
    )

    if missing_columns:

        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    if unexpected_columns:

        raise ValueError(
            f"Unexpected features: {unexpected_columns}"
        )

    if X.columns.duplicated().any():

        raise ValueError(
            "Duplicate feature columns detected."
        )

    if X.empty:

        raise ValueError(
            "Input dataset is empty."
        )


def build_preprocessor(scale_numerical=True):

    # Numerical preprocessing steps
    numerical_steps = [

        (
            "imputer",
            SimpleImputer(strategy="median")
        )

    ]

    # Apply scaling only when required
    if scale_numerical:

        numerical_steps.append(

            (
                "scaler",
                StandardScaler()
            )

        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    # Categorical preprocessing pipeline
    categorical_pipeline = Pipeline(

        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=None
                )
            )

        ]

    )

    # Combine numerical and categorical pipelines
    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),

            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )

        ],

        remainder="drop",

        verbose_feature_names_out=True

    )

    return preprocessor


def load_training_features():

    # Load only training features
    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv"
    )

    # Validate input schema
    validate_feature_schema(X_train)

    return X_train


def validate_transformed_data(
    X_original,
    X_transformed,
    preprocessor
):

    # Ensure row count is preserved
    if len(X_original) != len(X_transformed):

        raise ValueError(
            "Row count changed during preprocessing."
        )

    # Ensure all transformed values are finite
    if not np.isfinite(X_transformed).all():

        raise ValueError(
            "Non-finite transformed values detected."
        )

    # Retrieve transformed feature names
    feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Validate transformed feature count
    if len(feature_names) != X_transformed.shape[1]:

        raise ValueError(
            "Transformed feature count mismatch."
        )

    if len(set(feature_names)) != len(feature_names):

        raise ValueError(
            "Duplicate transformed feature names."
        )

    return feature_names


def display_preprocessing_summary(
    X_train,
    scale_numerical,
    model_name
):

    # Build a fresh preprocessing pipeline
    preprocessor = build_preprocessor(
        scale_numerical=scale_numerical
    )

    # Fit and transform training data only
    X_transformed = preprocessor.fit_transform(
        X_train
    )

    # Validate transformed output
    feature_names = validate_transformed_data(

        X_train,

        X_transformed,

        preprocessor

    )

    print(f"\nMODEL: {model_name}")
    print("-" * 70)

    print(f"Original Shape    : {X_train.shape}")

    print(
        f"Transformed Shape : {X_transformed.shape}"
    )

    print(
        f"Numerical Scaling : "
        f"{'YES' if scale_numerical else 'NO'}"
    )

    print(
        f"Missing Values    : "
        f"{np.isnan(X_transformed).sum()}"
    )

    print(
        f"Infinite Values   : "
        f"{np.isinf(X_transformed).sum()}"
    )

    print(
        f"Rows Preserved    : "
        f"{len(X_train) == len(X_transformed)}"
    )

    print("\nTRANSFORMED FEATURE NAMES")
    print("-" * 70)

    for index, feature in enumerate(
        feature_names,
        start=1
    ):

        print(f"{index:02d}. {feature}")

    # Inspect numerical preprocessing results
    numerical_output = X_transformed[
        :, :len(NUMERICAL_FEATURES)
    ]

    numerical_summary = pd.DataFrame({

        "Feature": NUMERICAL_FEATURES,

        "Mean": numerical_output.mean(axis=0),

        "Std": numerical_output.std(axis=0)

    })

    print("\nNUMERICAL TRANSFORMATION SUMMARY")
    print("-" * 70)

    print(
        numerical_summary
        .round(6)
        .to_string(index=False)
    )

    print("\nPreprocessing Validation: PASS")


if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - FEATURE PREPROCESSING")
    print("=" * 70)

    # Load training features
    X_train = load_training_features()

    print(f"Training Records      : {len(X_train):,}")

    print(
        f"Original Features     : {X_train.shape[1]}"
    )

    print(
        f"Numerical Features    : "
        f"{len(NUMERICAL_FEATURES)}"
    )

    print(
        f"Categorical Features  : "
        f"{len(CATEGORICAL_FEATURES)}"
    )

    print("Input Schema Status   : PASS")

    # Validate Logistic Regression preprocessing
    display_preprocessing_summary(

        X_train,

        scale_numerical=True,

        model_name="Logistic Regression"

    )

    # Validate Random Forest preprocessing
    display_preprocessing_summary(

        X_train,

        scale_numerical=False,

        model_name="Random Forest"

    )

    print("\n" + "=" * 70)

    print("Validation and Test Data Accessed: NO")
    print("Original Dataset Modified: NO")
    print("Model Training Performed: NO")
    print("Artifacts Serialized: NO")
    print("Preprocessing Status: SUCCESS")

    print("=" * 70)