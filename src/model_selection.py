import json
import pandas as pd

from train_baseline import (
    METRICS_DIR,
    RANDOM_STATE
)

from threshold_optimization import MIN_PRECISION


# --------------------------------------------------
# 1. Load previous optimization results
# --------------------------------------------------

def load_selection_data():

    summary = pd.read_csv(
        METRICS_DIR /
        "threshold_optimization_summary.csv"
    )

    with open(
        METRICS_DIR / "best_hyperparameters.json",
        "r"
    ) as file:

        best_parameters = json.load(file)

    with open(
        METRICS_DIR / "selected_thresholds.json",
        "r"
    ) as file:

        selected_thresholds = json.load(file)

    return (
        summary,
        best_parameters,
        selected_thresholds
    )


# --------------------------------------------------
# 2. Select final model using business criteria
# --------------------------------------------------

def select_final_model(summary):

    # Retain models evaluated at business thresholds
    candidates = summary[
        summary["Strategy"] == "Business_Threshold"
    ].copy()

    # Enforce minimum precision requirement
    candidates = candidates[
        candidates["Precision"] >= MIN_PRECISION
    ].copy()

    if candidates.empty:

        raise ValueError(
            "No model satisfies the minimum "
            "precision requirement."
        )

    # Rank models according to business objective
    candidates = candidates.sort_values(
        [
            "Recall",
            "Average_Precision",
            "Macro_F1"
        ],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    candidates.insert(
        0,
        "Rank",
        range(1, len(candidates) + 1)
    )

    # Select highest-ranked model
    selected = candidates.iloc[0]

    return selected, candidates


# --------------------------------------------------
# 3. Create reproducible model configuration
# --------------------------------------------------

def build_final_configuration(
    selected,
    best_parameters,
    selected_thresholds
):

    model_name = selected["Model"]

    # Retrieve exact threshold instead of
    # rounded terminal output
    threshold = selected_thresholds[
        model_name
    ]["Business_Threshold"]

    if threshold is None:
        raise ValueError("Selected threshold missing.")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold.")

    # Define model family
    model_family = {
        "Tuned_Logistic_Regression":
            "LogisticRegression",

        "Tuned_Random_Forest":
            "RandomForestClassifier"
    }[model_name]

    # Store fixed parameters as well as tuned parameters
    if model_family == "RandomForestClassifier":

        fixed_parameters = {
            "classifier__max_features": "sqrt",
            "classifier__bootstrap": True,
            "classifier__random_state": RANDOM_STATE,
            "classifier__n_jobs": 1
        }

    else:

        fixed_parameters = {
            "classifier__solver": "lbfgs",
            "classifier__penalty": "l2",
            "classifier__max_iter": 2000,
            "classifier__random_state": RANDOM_STATE
        }

    model_parameters = {
        **fixed_parameters,
        **best_parameters[model_name]
    }

    configuration = {

        "model_name": model_name,

        "model_family": model_family,

        "model_version": "1.0.0",

        "random_state": RANDOM_STATE,

        "decision_threshold": float(threshold),

        "classification_rule":
            "predict churn when score >= threshold",

        "minimum_precision": MIN_PRECISION,

        "selection_objective":
            "Maximum recall at minimum precision",

        "selection_tie_breakers": [
            "Average_Precision",
            "Macro_F1"
        ],

        "scale_numerical":
            model_family == "LogisticRegression",

        "hyperparameters": model_parameters,

        "target_mapping": {
            "Non_Churn": 0,
            "Churn": 1
        },

        "validation_metrics": {

            "accuracy": float(
                selected["Accuracy"]
            ),

            "precision": float(
                selected["Precision"]
            ),

            "recall": float(
                selected["Recall"]
            ),

            "f1_score": float(
                selected["F1_Score"]
            ),

            "macro_f1": float(
                selected["Macro_F1"]
            ),

            "roc_auc": float(
                selected["ROC_AUC"]
            ),

            "average_precision": float(
                selected["Average_Precision"]
            )

        },

        "validation_confusion_matrix": {

            "TN": int(selected["TN"]),
            "FP": int(selected["FP"]),
            "FN": int(selected["FN"]),
            "TP": int(selected["TP"])

        },

        "training_records": 4930,

        "validation_records": 1056,

        "input_feature_count": 19,

        "test_data_accessed": False,

        "selection_status": "SELECTED",

        "deployment_status": "PENDING"

    }

    return configuration


# --------------------------------------------------
# 4. Display model selection results
# --------------------------------------------------

def display_selection(
    candidates,
    configuration
):

    print("\n1. ELIGIBLE MODEL RANKING")
    print("-" * 70)

    columns = [
        "Rank",
        "Model",
        "Threshold",
        "Precision",
        "Recall",
        "Average_Precision",
        "Macro_F1"
    ]

    print(
        candidates[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n2. FINAL MODEL SELECTION")
    print("-" * 70)

    print(
        "Selected Model       :",
        configuration["model_name"]
    )

    print(
        "Model Family         :",
        configuration["model_family"]
    )

    print(
        "Model Version        :",
        configuration["model_version"]
    )

    print(
        "Decision Threshold   :",
        configuration["decision_threshold"]
    )

    print(
        "Minimum Precision    :",
        f"{MIN_PRECISION:.0%}"
    )

    print(
        "Selection Objective  :",
        configuration["selection_objective"]
    )

    print("\n3. FINAL MODEL HYPERPARAMETERS")
    print("-" * 70)

    for parameter, value in (
        configuration["hyperparameters"].items()
    ):

        print(f"{parameter:35s}: {value}")

    print("\n4. SELECTED MODEL VALIDATION METRICS")
    print("-" * 70)

    for metric, value in (
        configuration["validation_metrics"].items()
    ):

        print(f"{metric:25s}: {value:.4f}")

    print("\n5. VALIDATION CONFUSION MATRIX")
    print("-" * 70)

    for metric, value in (
        configuration[
            "validation_confusion_matrix"
        ].items()
    ):

        print(f"{metric:25s}: {value}")

    print("\n6. SELECTION VALIDATION")
    print("-" * 70)

    precision_pass = (
        configuration["validation_metrics"][
            "precision"
        ] >= MIN_PRECISION
    )

    print(
        "Minimum Precision Satisfied :",
        "YES" if precision_pass else "NO"
    )

    print("Test Data Accessed          : NO")
    print("Model Training Repeated     : NO")
    print("Model Artifacts Serialized  : NO")
    print("Final Model Selected        : YES")


# --------------------------------------------------
# 5. Save final model configuration
# --------------------------------------------------

def save_selection(
    candidates,
    configuration
):

    candidates.to_csv(
        METRICS_DIR /
        "final_model_selection_ranking.csv",
        index=False
    )

    with open(
        METRICS_DIR / "final_model_config.json",
        "w"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    print("\n7. GENERATED FILES")
    print("-" * 70)

    print(
        "reports/metrics/"
        "final_model_selection_ranking.csv"
    )

    print(
        "reports/metrics/"
        "final_model_config.json"
    )


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - FINAL MODEL SELECTION")
    print("=" * 70)

    # Load optimization results
    (
        summary,
        best_parameters,
        selected_thresholds

    ) = load_selection_data()

    # Select final model
    selected, candidates = select_final_model(
        summary
    )

    # Build reproducible configuration
    configuration = build_final_configuration(
        selected,
        best_parameters,
        selected_thresholds
    )

    # Display selection results
    display_selection(
        candidates,
        configuration
    )

    # Save configuration and ranking
    save_selection(
        candidates,
        configuration
    )

    print("\nFinal Model Selection: SUCCESS")
    print("=" * 70)