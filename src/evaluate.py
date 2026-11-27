import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
    brier_score_loss,
    log_loss,
    ConfusionMatrixDisplay
)

from hyperparameter_tuning import (
    build_search_configurations
)

from preprocessing import validate_feature_schema

from train_baseline import (
    load_model_data,
    DATA_DIR,
    METRICS_DIR
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

FIGURES_DIR = METRICS_DIR.parent / "figures"

CONFIG_PATH = (
    METRICS_DIR / "final_model_config.json"
)


# --------------------------------------------------
# 2. Load frozen model configuration
# --------------------------------------------------

def load_final_configuration():

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    if config["selection_status"] != "SELECTED":
        raise ValueError("Final model not selected.")

    threshold = config["decision_threshold"]

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold.")

    return config


# --------------------------------------------------
# 3. Reconstruct and fit selected pipeline
# --------------------------------------------------

def fit_final_model(config, X_train, y_train):

    configurations = build_search_configurations()

    model_name = config["model_name"]

    pipeline, _ = configurations[model_name]

    # Apply frozen hyperparameters
    pipeline.set_params(
        **config["hyperparameters"]
    )

    start_time = time.perf_counter()

    # Fit preprocessing and classifier on training only
    pipeline.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start_time
    )

    return pipeline, training_time


# --------------------------------------------------
# 4. Verify validation reproducibility
# --------------------------------------------------

def verify_validation(
    model,
    X_validation,
    y_validation,
    config
):

    threshold = config["decision_threshold"]

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    actual = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    expected = config[
        "validation_confusion_matrix"
    ]

    print("\n2. VALIDATION REPRODUCIBILITY")
    print("-" * 70)

    print("Expected:", expected)
    print("Actual  :", actual)

    # Stop before accessing test data if reproduction fails
    if actual != expected:

        raise ValueError(
            "Validation results do not match "
            "the frozen model configuration."
        )

    print("Validation Reproducibility: PASS")


# --------------------------------------------------
# 5. Load independent test dataset
# --------------------------------------------------

def load_test_data():

    X_test = pd.read_csv(
        DATA_DIR / "X_test.csv"
    )

    y_test = pd.read_csv(
        DATA_DIR / "y_test.csv"
    )["Churn"]

    validate_feature_schema(X_test)

    if len(X_test) != len(y_test):
        raise ValueError("Test row count mismatch.")

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Invalid test target classes.")

    if len(X_test) != 1057:
        raise ValueError("Unexpected test dataset size.")

    return X_test, y_test


# --------------------------------------------------
# 6. Calculate Recall at minimum precision
# --------------------------------------------------

def recall_at_precision(
    y_true,
    probabilities,
    minimum_precision
):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    # Exclude artificial PR curve endpoint,
    # which has no corresponding threshold
    eligible = (
        precision[:-1] >= minimum_precision
    )

    if not eligible.any():
        return None

    return float(
        recall[:-1][eligible].max()
    )


# --------------------------------------------------
# 7. Evaluate model at frozen threshold
# --------------------------------------------------

def calculate_metrics(
    y_true,
    probabilities,
    threshold,
    minimum_precision,
    dataset_name
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    churn_rate = float(y_true.mean())

    metrics = {

        "Dataset": dataset_name,

        "Records": len(y_true),

        "Churn_Rate": churn_rate,

        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Balanced_Accuracy": (
            balanced_accuracy_score(
                y_true, predictions
            )
        ),

        "Precision": precision,

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Specificity": (
            tn / (tn + fp)
        ),

        "F1_Score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "Average_Precision": (
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "Recall_at_Precision_60": (
            recall_at_precision(
                y_true,
                probabilities,
                minimum_precision
            )
        ),

        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        ),

        "Log_Loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        ),

        "Lift": (
            precision / churn_rate
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Flagged_Customers": int(tp + fp),

        "Flagged_Pct": (
            (tp + fp) / len(y_true) * 100
        ),

        "Minimum_Precision_Satisfied": bool(
            precision >= minimum_precision
        )

    }

    return metrics, predictions


# --------------------------------------------------
# 8. Display performance comparison
# --------------------------------------------------

def display_results(results):

    metric_columns = [

        "Dataset",
        "Accuracy",
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1_Score",
        "Macro_F1",
        "ROC_AUC",
        "Average_Precision"

    ]

    print("\n4. FINAL MODEL PERFORMANCE")
    print("-" * 70)

    print(
        results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n5. ADDITIONAL EVALUATION METRICS")
    print("-" * 70)

    print(
        results[[
            "Dataset",
            "Recall_at_Precision_60",
            "Brier_Score",
            "Log_Loss",
            "Lift",
            "Flagged_Customers",
            "Flagged_Pct"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\n6. CONFUSION MATRIX COMPARISON")
    print("-" * 70)

    print(
        results[[
            "Dataset",
            "TN",
            "FP",
            "FN",
            "TP"
        ]].to_string(index=False)
    )

    # Compare validation and test performance
    comparison = results.set_index("Dataset")

    gap_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "Macro_F1",
        "ROC_AUC",
        "Average_Precision"
    ]

    gap = pd.DataFrame({

        "Validation": comparison.loc[
            "Validation", gap_metrics
        ],

        "Test": comparison.loc[
            "Test", gap_metrics
        ]

    })

    gap["Validation_Test_Gap"] = (
        gap["Validation"] - gap["Test"]
    )

    print("\n7. VALIDATION-TEST GENERALIZATION")
    print("-" * 70)

    print(gap.round(4).to_string())

    return gap


# --------------------------------------------------
# 9. Generate evaluation figures
# --------------------------------------------------

def generate_figures(
    y_test,
    test_probabilities,
    test_predictions,
    y_validation,
    validation_probabilities,
    test_metrics
):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Figure 1: Test confusion matrix
    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(

        y_test,
        test_predictions,

        labels=[0, 1],

        display_labels=[
            "Non-Churn",
            "Churn"
        ],

        cmap="Blues",
        colorbar=False,
        ax=ax

    )

    ax.set_title(
        "Final Model - Test Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        "final_test_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 2: Validation and test ROC curves
    fig, ax = plt.subplots(figsize=(8, 6))

    datasets = [

        (
            "Validation",
            y_validation,
            validation_probabilities
        ),

        (
            "Test",
            y_test,
            test_probabilities
        )

    ]

    for name, y_true, probabilities in datasets:

        fpr, tpr, _ = roc_curve(
            y_true,
            probabilities
        )

        auc = roc_auc_score(
            y_true,
            probabilities
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC={auc:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="No-skill baseline"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Final Model - ROC Curve")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "final_roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 3: Precision-recall curves
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, y_true, probabilities in datasets:

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                probabilities
            )
        )

        ap = average_precision_score(
            y_true,
            probabilities
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{name} (AP={ap:.4f})"
        )

    # Mark frozen threshold performance on test data
    ax.scatter(

        test_metrics["Recall"],
        test_metrics["Precision"],

        color="red",
        s=90,
        zorder=5,

        label="Frozen operating threshold"

    )

    ax.axhline(
        0.60,
        linestyle=":",
        color="grey",
        label="Minimum precision"
    )

    ax.axhline(
        y_test.mean(),
        linestyle="--",
        color="black",
        label="Test churn rate"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Final Model - Precision Recall Curve"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        "final_precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 10. Save aggregate evaluation results
# --------------------------------------------------

def save_results(
    results,
    gap,
    y_test,
    test_predictions
):

    results.to_csv(
        METRICS_DIR /
        "final_model_evaluation.csv",
        index=False
    )

    gap.to_csv(
        METRICS_DIR /
        "validation_test_comparison.csv"
    )

    report = classification_report(

        y_test,
        test_predictions,

        labels=[0, 1],

        target_names=[
            "Non_Churn",
            "Churn"
        ],

        output_dict=True,
        zero_division=0

    )

    pd.DataFrame(report).transpose().to_csv(
        METRICS_DIR /
        "final_test_classification_report.csv"
    )

    print("\n9. TEST CLASSIFICATION REPORT")
    print("-" * 70)

    print(
        classification_report(

            y_test,
            test_predictions,

            labels=[0, 1],

            target_names=[
                "Non_Churn",
                "Churn"
            ],

            digits=4,
            zero_division=0

        )
    )


# --------------------------------------------------
# 11. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - INDEPENDENT TEST EVALUATION")
    print("=" * 70)

    # Load frozen model configuration
    config = load_final_configuration()

    threshold = config["decision_threshold"]

    minimum_precision = config[
        "minimum_precision"
    ]

    print("\n1. FINAL MODEL CONFIGURATION")
    print("-" * 70)

    print("Model:", config["model_name"])
    print("Version:", config["model_version"])
    print("Threshold:", threshold)
    print(
        "Minimum Precision:",
        minimum_precision
    )

    # Load training and validation datasets
    (
        X_train,
        y_train,
        X_validation,
        y_validation

    ) = load_model_data()

    # Refit frozen model on training data
    model, training_time = fit_final_model(

        config,
        X_train,
        y_train

    )

    print(
        f"Training Time: "
        f"{training_time:.4f} seconds"
    )

    print(
        "Transformed Features:",
        len(
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        )
    )

    # Verify reproducibility before test access
    verify_validation(

        model,
        X_validation,
        y_validation,
        config

    )

    # Access independent test data
    X_test, y_test = load_test_data()

    print("\n3. INDEPENDENT TEST DATASET")
    print("-" * 70)

    print(f"Test Records: {len(X_test):,}")

    print(
        f"Non-Churn Records: "
        f"{(y_test == 0).sum():,}"
    )

    print(
        f"Churn Records: "
        f"{(y_test == 1).sum():,}"
    )

    print(f"Test Churn Rate: {y_test.mean():.2%}")

    # Generate model scores
    train_probabilities = model.predict_proba(
        X_train
    )[:, 1]

    validation_probabilities = (
        model.predict_proba(
            X_validation
        )[:, 1]
    )

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # Evaluate training dataset
    train_metrics, _ = calculate_metrics(

        y_train,
        train_probabilities,
        threshold,
        minimum_precision,
        "Train"

    )

    # Evaluate validation dataset
    validation_metrics, _ = calculate_metrics(

        y_validation,
        validation_probabilities,
        threshold,
        minimum_precision,
        "Validation"

    )

    # Evaluate independent test dataset
    test_metrics, test_predictions = (
        calculate_metrics(

            y_test,
            test_probabilities,
            threshold,
            minimum_precision,
            "Test"

        )
    )

    # Combine aggregate results
    results = pd.DataFrame([

        train_metrics,
        validation_metrics,
        test_metrics

    ])

    gap = display_results(results)

    # Assess test precision requirement
    print("\n8. BUSINESS REQUIREMENT ASSESSMENT")
    print("-" * 70)

    print(
        f"Required Precision: "
        f"{minimum_precision:.2%}"
    )

    print(
        f"Actual Test Precision: "
        f"{test_metrics['Precision']:.2%}"
    )

    print(
        f"Actual Test Recall: "
        f"{test_metrics['Recall']:.2%}"
    )

    print(
        "Minimum Precision Satisfied:",
        "YES"
        if test_metrics[
            "Minimum_Precision_Satisfied"
        ]
        else "NO"
    )

    # Generate evaluation charts
    generate_figures(

        y_test,
        test_probabilities,
        test_predictions,
        y_validation,
        validation_probabilities,
        test_metrics

    )

    # Save aggregate reports
    save_results(

        results,
        gap,
        y_test,
        test_predictions

    )

    print("\n10. GENERATED REPORTS")
    print("-" * 70)

    print(
        "reports/metrics/"
        "final_model_evaluation.csv"
    )

    print(
        "reports/metrics/"
        "validation_test_comparison.csv"
    )

    print(
        "reports/metrics/"
        "final_test_classification_report.csv"
    )

    print(
        "reports/figures/"
        "final_test_confusion_matrix.png"
    )

    print(
        "reports/figures/"
        "final_roc_curve.png"
    )

    print(
        "reports/figures/"
        "final_precision_recall_curve.png"
    )

    print("\n11. EVALUATION INTEGRITY")
    print("-" * 70)

    print("Test Data Accessed: YES")
    print("Test Data Used for Training: NO")
    print("Hyperparameters Modified: NO")
    print("Decision Threshold Modified: NO")
    print("Model Selection Modified: NO")
    print("Customer-Level Predictions Exported: NO")
    print("Model Artifacts Serialized: NO")

    print("\nIndependent Test Evaluation: SUCCESS")
    print("=" * 70)