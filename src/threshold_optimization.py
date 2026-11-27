import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)

from hyperparameter_tuning import (
    build_search_configurations
)

from train_baseline import (
    load_model_data,
    METRICS_DIR
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MIN_PRECISION = 0.60
DEFAULT_THRESHOLD = 0.50

FIGURES_DIR = METRICS_DIR.parent / "figures"


# --------------------------------------------------
# 2. Load optimized hyperparameters
# --------------------------------------------------

def load_best_parameters():

    # Verify that previous reports are readable
    required_reports = [
        "hyperparameter_tuning_summary.csv",
        "tuned_model_metrics.csv",
        "cross_validation_results.csv"
    ]

    for filename in required_reports:

        report = pd.read_csv(
            METRICS_DIR / filename
        )

        if report.empty:
            raise ValueError(
                f"Empty report: {filename}"
            )

        print(f"Verified: {filename}")

    # Load saved best hyperparameters
    with open(
        METRICS_DIR / "best_hyperparameters.json",
        "r"
    ) as file:

        parameters = json.load(file)

    print("Verified: best_hyperparameters.json")

    return parameters


# --------------------------------------------------
# 3. Evaluate a specific threshold
# --------------------------------------------------

def evaluate_threshold(
    y_true,
    probabilities,
    threshold
):

    # Convert prediction scores into class labels
    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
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

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),

        "Flagged_Customers": int(tp + fp),

        "Flagged_Pct": (
            (tp + fp) / len(y_true) * 100
        )
    }


# --------------------------------------------------
# 4. Search candidate thresholds
# --------------------------------------------------

def search_thresholds(
    y_true,
    probabilities
):

    # Include every distinct prediction score
    # and the default decision threshold
    thresholds = np.unique(
        np.concatenate([
            probabilities,
            [DEFAULT_THRESHOLD]
        ])
    )

    results = []

    for threshold in thresholds:

        metrics = evaluate_threshold(
            y_true,
            probabilities,
            threshold
        )

        results.append(metrics)

    return pd.DataFrame(results)


# --------------------------------------------------
# 5. Select operating thresholds
# --------------------------------------------------

def select_thresholds(results):

    # Default threshold performance
    default_result = results.loc[
        results["Threshold"]
        == DEFAULT_THRESHOLD
    ].iloc[0]

    # Threshold maximizing Macro F1
    best_macro_f1 = results.sort_values(
        ["Macro_F1", "Precision", "Threshold"],
        ascending=[False, False, False]
    ).iloc[0]

    # Apply minimum precision constraint
    eligible = results[
        (results["Precision"] >= MIN_PRECISION)
        & (results["Flagged_Customers"] > 0)
    ]

    # Do not silently relax the business constraint
    if eligible.empty:

        best_business = None

    else:

        # Maximize recall, then precision
        best_business = eligible.sort_values(
            ["Recall", "Precision", "Threshold"],
            ascending=[False, False, False]
        ).iloc[0]

    return {
        "Default_Threshold": default_result,
        "Maximum_Macro_F1": best_macro_f1,
        "Business_Threshold": best_business
    }


# --------------------------------------------------
# 6. Train optimized models and evaluate thresholds
# --------------------------------------------------

def optimize_thresholds(
    X_train,
    y_train,
    X_validation,
    y_validation,
    best_parameters
):

    configurations = build_search_configurations()

    summary = []
    threshold_results = []
    selected_parameters = {}

    # Create precision-recall visualization
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for model_name, parameters in (
        best_parameters.items()
    ):

        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)

        # Retrieve existing model pipeline
        pipeline, _ = configurations[model_name]

        # Apply previously optimized parameters
        pipeline.set_params(**parameters)

        # Refit using training data only
        pipeline.fit(X_train, y_train)

        # Generate independent validation scores
        probabilities = pipeline.predict_proba(
            X_validation
        )[:, 1]

        # Threshold-independent metrics
        roc_auc = roc_auc_score(
            y_validation,
            probabilities
        )

        average_precision = average_precision_score(
            y_validation,
            probabilities
        )

        print(f"ROC-AUC: {roc_auc:.4f}")
        print(
            f"Average Precision: "
            f"{average_precision:.4f}"
        )

        # Evaluate candidate thresholds
        results = search_thresholds(
            y_validation,
            probabilities
        )

        print(
            f"Thresholds Evaluated: "
            f"{len(results):,}"
        )

        # Select operating points
        selected = select_thresholds(results)

        selected_parameters[model_name] = {}

        for strategy, result in selected.items():

            if result is None:

                print(
                    f"{strategy}: "
                    "No feasible threshold"
                )

                selected_parameters[
                    model_name
                ][strategy] = None

                continue

            record = result.to_dict()

            record["Model"] = model_name
            record["Strategy"] = strategy
            record["ROC_AUC"] = roc_auc
            record["Average_Precision"] = (
                average_precision
            )

            summary.append(record)

            # Save full precision threshold
            selected_parameters[
                model_name
            ][strategy] = float(
                result["Threshold"]
            )

        # Save aggregate threshold results
        results.insert(0, "Model", model_name)

        threshold_results.append(results)

        # Generate precision-recall curve
        precision, recall, _ = (
            precision_recall_curve(
                y_validation,
                probabilities
            )
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=(
                f"{model_name} "
                f"(AP={average_precision:.4f})"
            )
        )

        # Mark selected business threshold
        business = selected["Business_Threshold"]

        if business is not None:

            ax.scatter(
                business["Recall"],
                business["Precision"],
                s=90,
                zorder=5
            )

    # Add baseline churn rate
    ax.axhline(
        y_validation.mean(),
        linestyle="--",
        color="grey",
        label="Baseline churn rate"
    )

    # Add minimum precision requirement
    ax.axhline(
        MIN_PRECISION,
        linestyle=":",
        color="red",
        label="Minimum precision (60%)"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Precision-Recall Curve - Validation Data"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        FIGURES_DIR / "precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return (
        pd.DataFrame(summary),

        pd.concat(
            threshold_results,
            ignore_index=True
        ),

        selected_parameters
    )


# --------------------------------------------------
# 7. Display threshold comparison
# --------------------------------------------------

def display_results(summary):

    columns = [
        "Model",
        "Strategy",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "Macro_F1"
    ]

    print("\n" + "=" * 70)
    print("THRESHOLD PERFORMANCE COMPARISON")
    print("=" * 70)

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nCONFUSION MATRIX COMPARISON")
    print("-" * 70)

    print(
        summary[[
            "Model",
            "Strategy",
            "TN",
            "FP",
            "FN",
            "TP",
            "Flagged_Customers",
            "Flagged_Pct"
        ]]
        .round(2)
        .to_string(index=False)
    )

    # Compare business operating points
    business = summary[
        summary["Strategy"]
        == "Business_Threshold"
    ].sort_values(
        ["Recall", "Precision"],
        ascending=False
    )

    print("\nBUSINESS THRESHOLD COMPARISON")
    print("-" * 70)

    if business.empty:

        print(
            "No model satisfies the "
            "minimum precision requirement."
        )

    else:

        print(
            business[[
                "Model",
                "Threshold",
                "Precision",
                "Recall",
                "Macro_F1",
                "Average_Precision",
                "TP",
                "FP",
                "FN"
            ]]
            .round(4)
            .to_string(index=False)
        )


# --------------------------------------------------
# 8. Save aggregate results
# --------------------------------------------------

def save_results(
    summary,
    threshold_results,
    selected_parameters
):

    summary.to_csv(
        METRICS_DIR /
        "threshold_optimization_summary.csv",
        index=False
    )

    threshold_results.to_csv(
        METRICS_DIR /
        "threshold_search_results.csv",
        index=False
    )

    with open(
        METRICS_DIR /
        "selected_thresholds.json",
        "w"
    ) as file:

        json.dump(
            selected_parameters,
            file,
            indent=4
        )

    print("\nGENERATED REPORTS")
    print("-" * 70)

    print(
        "reports/metrics/"
        "threshold_optimization_summary.csv"
    )

    print(
        "reports/metrics/"
        "threshold_search_results.csv"
    )

    print(
        "reports/metrics/"
        "selected_thresholds.json"
    )

    print(
        "reports/figures/"
        "precision_recall_curve.png"
    )


# --------------------------------------------------
# 9. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print(
        "CUSTOMER CHURN - "
        "DECISION THRESHOLD OPTIMIZATION"
    )
    print("=" * 70)

    # Load and verify previous tuning results
    best_parameters = load_best_parameters()

    # Load training and validation datasets
    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_model_data()

    print(
        f"\nTraining Records: "
        f"{len(X_train):,}"
    )

    print(
        f"Validation Records: "
        f"{len(X_validation):,}"
    )

    print(
        f"Minimum Precision: "
        f"{MIN_PRECISION:.0%}"
    )

    print(
        "Optimization Objective: "
        "Maximum Recall"
    )

    # Perform threshold optimization
    (
        summary,
        threshold_results,
        selected_parameters
    ) = optimize_thresholds(
        X_train,
        y_train,
        X_validation,
        y_validation,
        best_parameters
    )

    # Display and save results
    display_results(summary)

    save_results(
        summary,
        threshold_results,
        selected_parameters
    )

    print("\nTest Data Accessed: NO")

    print(
        "Hyperparameter Search Repeated: NO"
    )

    print("Model Artifacts Serialized: NO")
    print("Final Model Selected: NO")
    print("Threshold Optimization: SUCCESS")

    print("=" * 70)