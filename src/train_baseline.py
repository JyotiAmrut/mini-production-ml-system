import time
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.utils.class_weight import (
    compute_class_weight
)

from data_pipeline import PROJECT_ROOT

from preprocessing import (
    build_preprocessor,
    validate_feature_schema
)


# Define project directories
DATA_DIR = PROJECT_ROOT / "data" / "processed"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

RANDOM_STATE = 42
THRESHOLD = 0.50


def load_model_data():

    # Load training and validation datasets only
    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv"
    )

    y_train = pd.read_csv(
        DATA_DIR / "y_train.csv"
    )["Churn"]

    X_validation = pd.read_csv(
        DATA_DIR / "X_validation.csv"
    )

    y_validation = pd.read_csv(
        DATA_DIR / "y_validation.csv"
    )["Churn"]

    # Validate feature schemas
    validate_feature_schema(X_train)
    validate_feature_schema(X_validation)

    # Validate feature-target alignment
    if len(X_train) != len(y_train):
        raise ValueError("Training row count mismatch.")

    if len(X_validation) != len(y_validation):
        raise ValueError("Validation row count mismatch.")

    # Validate binary target classes
    for target in [y_train, y_validation]:

        if set(target.unique()) != {0, 1}:
            raise ValueError("Invalid target classes.")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


def build_baseline_models():

    # No-skill majority class benchmark
    dummy = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=False
            )
        ),

        (
            "classifier",
            DummyClassifier(
                strategy="most_frequent"
            )
        )

    ])

    # Standard regularized Logistic Regression
    logistic = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )

    ])

    # Logistic Regression with balanced class weights
    weighted_logistic = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="lbfgs",
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )

    ])

    return {

        "Dummy_Classifier": dummy,

        "Logistic_Regression": logistic,

        "Weighted_Logistic_Regression": weighted_logistic

    }


def evaluate_model(
    model,
    X,
    y,
    model_name,
    dataset_name,
    training_time
):

    # Obtain positive-class probability
    probabilities = model.predict_proba(X)[:, 1]

    # Convert probabilities to class predictions
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Calculate classification metrics
    results = {

        "Model": model_name,

        "Dataset": dataset_name,

        "Threshold": THRESHOLD,

        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Precision": precision_score(
            y, predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y, predictions,
            zero_division=0
        ),

        "F1_Score": f1_score(
            y, predictions,
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y, probabilities
        ),

        "Average_Precision": average_precision_score(
            y, probabilities
        ),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp),

        "Training_Time_Seconds": training_time

    }

    return results


def display_class_weights(y_train):

    # Calculate balanced class weights
    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    print("\n1. CLASS IMBALANCE ASSESSMENT")
    print("-" * 70)

    print(
        f"Non-Churn Records : "
        f"{(y_train == 0).sum():,}"
    )

    print(
        f"Churn Records     : "
        f"{(y_train == 1).sum():,}"
    )

    print(
        f"Training Churn Rate : "
        f"{y_train.mean():.2%}"
    )

    print(f"Class 0 Weight : {weights[0]:.4f}")
    print(f"Class 1 Weight : {weights[1]:.4f}")

    print(
        f"Relative Churn Weight : "
        f"{weights[1] / weights[0]:.4f}"
    )


def train_baseline_models(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    models = build_baseline_models()

    all_results = []

    print("\n2. BASELINE MODEL TRAINING")
    print("-" * 70)

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        # Measure complete pipeline fitting time
        start_time = time.perf_counter()

        # Fit preprocessing and classifier on training only
        model.fit(X_train, y_train)

        training_time = (
            time.perf_counter() - start_time
        )

        print(
            f"Training Time : "
            f"{training_time:.4f} seconds"
        )

        # Evaluate training performance
        train_results = evaluate_model(

            model,
            X_train,
            y_train,
            model_name,
            "Train",
            training_time

        )

        # Evaluate unseen validation performance
        validation_results = evaluate_model(

            model,
            X_validation,
            y_validation,
            model_name,
            "Validation",
            training_time

        )

        all_results.extend([
            train_results,
            validation_results
        ])

        # Report Logistic Regression convergence
        classifier = model.named_steps["classifier"]

        if isinstance(
            classifier,
            LogisticRegression
        ):

            print(
                f"Iterations Used : "
                f"{classifier.n_iter_.max()}"
            )

        print("Training Status: SUCCESS")

    return pd.DataFrame(all_results)


def display_results(results):

    metric_columns = [

        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "Macro_F1",
        "ROC_AUC",
        "Average_Precision"

    ]

    print("\n3. TRAINING PERFORMANCE")
    print("-" * 70)

    train_results = results[
        results["Dataset"] == "Train"
    ]

    print(
        train_results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n4. VALIDATION PERFORMANCE")
    print("-" * 70)

    validation_results = results[
        results["Dataset"] == "Validation"
    ].copy()

    print(
        validation_results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n5. VALIDATION CONFUSION MATRICES")
    print("-" * 70)

    print(
        validation_results[[
            "Model",
            "TN",
            "FP",
            "FN",
            "TP"
        ]].to_string(index=False)
    )

    print("\n6. VALIDATION MODEL RANKING")
    print("-" * 70)

    # Rank models by threshold-independent AP
    ranking = validation_results.sort_values(
        "Average_Precision",
        ascending=False
    )

    print(
        ranking[[
            "Model",
            "Average_Precision",
            "ROC_AUC",
            "Macro_F1",
            "Training_Time_Seconds"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # Save aggregated model performance
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.round(6).to_csv(

        METRICS_DIR / "baseline_model_metrics.csv",

        index=False

    )

    ranking.round(6).to_csv(

        METRICS_DIR / "baseline_validation_ranking.csv",

        index=False

    )


if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - BASELINE MODEL DEVELOPMENT")
    print("=" * 70)

    # Load training and validation data
    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_model_data()

    print(f"Training Records   : {len(X_train):,}")
    print(f"Validation Records : {len(X_validation):,}")
    print(f"Input Features     : {X_train.shape[1]}")
    print(f"Decision Threshold : {THRESHOLD:.2f}")
    print(f"Random Seed        : {RANDOM_STATE}")

    # Display class weights
    display_class_weights(y_train)

    # Train and evaluate baseline models
    results = train_baseline_models(

        X_train,
        y_train,
        X_validation,
        y_validation

    )

    # Display and save model performance
    display_results(results)

    print("\n7. GENERATED REPORTS")
    print("-" * 70)

    print("reports/metrics/baseline_model_metrics.csv")

    print("reports/metrics/baseline_validation_ranking.csv")

    print("\nTest Data Accessed: NO")
    print("Hyperparameter Tuning Performed: NO")
    print("Threshold Optimization Performed: NO")
    print("Model Artifacts Serialized: NO")
    print("Baseline Model Training: SUCCESS")
    print("=" * 70)