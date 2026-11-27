import json
import time
import hashlib
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn

from datetime import datetime, timezone

from sklearn.metrics import confusion_matrix

from data_pipeline import PROJECT_ROOT

from preprocessing import EXPECTED_FEATURES

from train_baseline import (
    load_model_data,
    METRICS_DIR
)

from evaluate import (
    load_final_configuration,
    fit_final_model,
    verify_validation
)


# --------------------------------------------------
# 1. Artifact configuration
# --------------------------------------------------

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = (
    ARTIFACTS_DIR / "churn_pipeline.joblib"
)

METADATA_PATH = (
    ARTIFACTS_DIR / "model_metadata.json"
)

COMPRESSION_LEVEL = 3


# --------------------------------------------------
# 2. Generate SHA-256 checksum
# --------------------------------------------------

def calculate_checksum(file_path):

    sha256 = hashlib.sha256()

    # Read in chunks to avoid unnecessary memory use
    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 3. Serialize fitted pipeline
# --------------------------------------------------

def serialize_model(model):

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    start_time = time.perf_counter()

    # Save preprocessing and classifier together
    joblib.dump(
        model,
        MODEL_PATH,
        compress=COMPRESSION_LEVEL
    )

    serialization_time = (
        time.perf_counter() - start_time
    )

    artifact_size = MODEL_PATH.stat().st_size

    if artifact_size == 0:
        raise ValueError("Empty model artifact.")

    checksum = calculate_checksum(MODEL_PATH)

    print("\n3. MODEL SERIALIZATION")
    print("-" * 70)

    print(
        "Artifact:",
        MODEL_PATH.relative_to(PROJECT_ROOT)
    )

    print(
        f"Artifact Size (KB): "
        f"{artifact_size / 1024:.2f}"
    )

    print(
        f"Artifact Size (MB): "
        f"{artifact_size / (1024 ** 2):.4f}"
    )

    print(
        f"Serialization Time: "
        f"{serialization_time:.4f} seconds"
    )

    print("Compression Level:", COMPRESSION_LEVEL)

    print("SHA-256:", checksum)

    print("Model Serialization: SUCCESS")

    return artifact_size, checksum


# --------------------------------------------------
# 4. Reload and verify serialized pipeline
# --------------------------------------------------

def verify_serialized_model(
    original_model,
    X_validation,
    y_validation,
    config,
    expected_checksum
):

    print("\n4. ARTIFACT INTEGRITY VERIFICATION")
    print("-" * 70)

    # Verify file integrity before loading
    actual_checksum = calculate_checksum(
        MODEL_PATH
    )

    if actual_checksum != expected_checksum:

        raise ValueError(
            "Model artifact checksum mismatch."
        )

    print("Checksum Verification: PASS")

    # Load only the locally generated trusted artifact
    start_time = time.perf_counter()

    loaded_model = joblib.load(MODEL_PATH)

    loading_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Artifact Loading Time: "
        f"{loading_time:.4f} seconds"
    )

    # Generate predictions before serialization
    original_probabilities = (
        original_model.predict_proba(
            X_validation
        )[:, 1]
    )

    # Generate predictions after serialization
    loaded_probabilities = (
        loaded_model.predict_proba(
            X_validation
        )[:, 1]
    )

    # Compare prediction scores
    max_difference = float(
        np.max(
            np.abs(
                original_probabilities -
                loaded_probabilities
            )
        )
    )

    probabilities_match = np.allclose(

        original_probabilities,
        loaded_probabilities,

        rtol=0,
        atol=1e-12

    )

    threshold = config["decision_threshold"]

    # Compare classification decisions
    original_predictions = (
        original_probabilities >= threshold
    ).astype(int)

    loaded_predictions = (
        loaded_probabilities >= threshold
    ).astype(int)

    predictions_match = np.array_equal(

        original_predictions,
        loaded_predictions

    )

    if not probabilities_match:

        raise ValueError(
            "Prediction scores changed after "
            "serialization."
        )

    if not predictions_match:

        raise ValueError(
            "Classification decisions changed "
            "after serialization."
        )

    # Verify transformed feature names
    original_features = (
        original_model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    loaded_features = (
        loaded_model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    if not np.array_equal(
        original_features,
        loaded_features
    ):

        raise ValueError(
            "Transformed feature names changed."
        )

    # Verify target class ordering
    if not np.array_equal(
        loaded_model.classes_,
        np.array([0, 1])
    ):

        raise ValueError(
            "Unexpected model class ordering."
        )

    # Verify confusion matrix after loading
    tn, fp, fn, tp = confusion_matrix(

        y_validation,
        loaded_predictions,
        labels=[0, 1]

    ).ravel()

    actual_confusion_matrix = {

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)

    }

    expected_confusion_matrix = config[
        "validation_confusion_matrix"
    ]

    if (
        actual_confusion_matrix
        != expected_confusion_matrix
    ):

        raise ValueError(
            "Serialized model validation "
            "performance mismatch."
        )

    print("\n5. PREDICTION CONSISTENCY")
    print("-" * 70)

    print(
        f"Validation Records: "
        f"{len(X_validation):,}"
    )

    print(
        f"Maximum Score Difference: "
        f"{max_difference:.12f}"
    )

    print("Prediction Score Consistency: PASS")

    print("Classification Consistency: PASS")

    print("Transformed Feature Consistency: PASS")

    print("Target Class Ordering: PASS")

    print(
        "Reloaded Confusion Matrix:",
        actual_confusion_matrix
    )

    print("Validation Reproducibility: PASS")

    return loaded_model, loading_time


# --------------------------------------------------
# 5. Generate model metadata
# --------------------------------------------------

def build_metadata(
    model,
    config,
    X_train,
    training_time,
    artifact_size,
    checksum
):

    # Load aggregate evaluation results only
    evaluation = pd.read_csv(
        METRICS_DIR /
        "final_model_evaluation.csv"
    )

    test_results = evaluation.loc[
        evaluation["Dataset"] == "Test"
    ].iloc[0]

    # Verify evaluation used the frozen threshold
    if not np.isclose(

        float(test_results["Threshold"]),

        config["decision_threshold"],

        rtol=0,
        atol=1e-12

    ):

        raise ValueError(
            "Evaluation threshold mismatch."
        )

    # Extract fitted transformed feature names
    transformed_features = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
        .tolist()
    )

    metadata = {

        "model_name": config["model_name"],

        "model_family": config["model_family"],

        "model_version": config["model_version"],

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "artifact": {

            "filename": MODEL_PATH.name,

            "serialization_format": "joblib",

            "compression_level":
                COMPRESSION_LEVEL,

            "size_bytes": int(artifact_size),

            "sha256": checksum

        },

        "decision_threshold": config[
            "decision_threshold"
        ],

        "classification_rule": config[
            "classification_rule"
        ],

        "minimum_precision": config[
            "minimum_precision"
        ],

        "target_mapping": config[
            "target_mapping"
        ],

        "hyperparameters": config[
            "hyperparameters"
        ],

        "input_schema": {

            "feature_count": len(
                EXPECTED_FEATURES
            ),

            "feature_names": EXPECTED_FEATURES,

            "feature_dtypes": {

                column: str(X_train[column].dtype)

                for column in EXPECTED_FEATURES

            }

        },

        "transformed_schema": {

            "feature_count": len(
                transformed_features
            ),

            "feature_names": transformed_features

        },

        "training": {

            "records": len(X_train),

            "random_state": config[
                "random_state"
            ],

            "training_time_seconds": float(
                training_time
            )

        },

        "validation_metrics": config[
            "validation_metrics"
        ],

        "test_metrics": {

            "records": int(
                test_results["Records"]
            ),

            "accuracy": float(
                test_results["Accuracy"]
            ),

            "precision": float(
                test_results["Precision"]
            ),

            "recall": float(
                test_results["Recall"]
            ),

            "macro_f1": float(
                test_results["Macro_F1"]
            ),

            "roc_auc": float(
                test_results["ROC_AUC"]
            ),

            "average_precision": float(
                test_results["Average_Precision"]
            ),

            "lift": float(
                test_results["Lift"]
            ),

            "minimum_precision_satisfied": bool(
                float(test_results["Precision"])
                >= config["minimum_precision"]
            )

        },

        "runtime_versions": {

            "python": platform.python_version(),

            "scikit_learn": sklearn.__version__,

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "joblib": joblib.__version__

        },

        "artifact_verification_status": "PASS",

        "deployment_status": "PENDING"

    }

    return metadata


# --------------------------------------------------
# 6. Save metadata
# --------------------------------------------------

def save_metadata(metadata):

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            allow_nan=False
        )

    # Verify saved metadata is readable
    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        saved_metadata = json.load(file)

    if (
        saved_metadata["artifact"]["sha256"]
        != calculate_checksum(MODEL_PATH)
    ):

        raise ValueError(
            "Metadata checksum mismatch."
        )

    print("\n6. MODEL METADATA")
    print("-" * 70)

    print(
        "Model Version:",
        metadata["model_version"]
    )

    print(
        "Decision Threshold:",
        metadata["decision_threshold"]
    )

    print(
        "Input Features:",
        metadata["input_schema"]["feature_count"]
    )

    print(
        "Transformed Features:",
        metadata[
            "transformed_schema"
        ]["feature_count"]
    )

    print(
        "Python Version:",
        metadata["runtime_versions"]["python"]
    )

    print(
        "Scikit-Learn Version:",
        metadata[
            "runtime_versions"
        ]["scikit_learn"]
    )

    print(
        "Test Precision:",
        f"{metadata['test_metrics']['precision']:.4f}"
    )

    print("Metadata Verification: PASS")


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - MODEL ARTIFACT GENERATION")
    print("=" * 70)

    # Load frozen model configuration
    config = load_final_configuration()

    # Load training and validation datasets only
    (
        X_train,
        y_train,
        X_validation,
        y_validation

    ) = load_model_data()

    print("\n1. FINAL MODEL TRAINING")
    print("-" * 70)

    print("Model:", config["model_name"])

    print("Version:", config["model_version"])

    print(
        f"Training Records: "
        f"{len(X_train):,}"
    )

    print(
        f"Validation Records: "
        f"{len(X_validation):,}"
    )

    print(
        "Decision Threshold:",
        config["decision_threshold"]
    )

    # Refit model using frozen configuration
    model, training_time = fit_final_model(

        config,
        X_train,
        y_train

    )

    print(
        f"Training Time: "
        f"{training_time:.4f} seconds"
    )

    # Verify reproducibility before serialization
    verify_validation(

        model,
        X_validation,
        y_validation,
        config

    )

    # Serialize complete fitted pipeline
    artifact_size, checksum = serialize_model(
        model
    )

    # Reload artifact and verify predictions
    loaded_model, loading_time = (
        verify_serialized_model(

            model,
            X_validation,
            y_validation,
            config,
            checksum

        )
    )

    # Generate reproducible deployment metadata
    metadata = build_metadata(

        loaded_model,
        config,
        X_train,
        training_time,
        artifact_size,
        checksum

    )

    # Save and verify metadata
    save_metadata(metadata)

    print("\n7. GENERATED ARTIFACTS")
    print("-" * 70)

    print("artifacts/churn_pipeline.joblib")
    print("artifacts/model_metadata.json")

    print("\n8. ARTIFACT GENERATION INTEGRITY")
    print("-" * 70)

    print("Raw Test Data Accessed: NO")

    print("Aggregate Test Metrics Accessed: YES")

    print("Hyperparameters Modified: NO")

    print("Decision Threshold Modified: NO")

    print("Preprocessing Serialized: YES")

    print("Classifier Serialized: YES")

    print("Prediction Consistency: PASS")

    print("Artifact Integrity: PASS")

    print("Deployment Status: PENDING")

    print("\nModel Artifact Generation: SUCCESS")

    print("=" * 70)