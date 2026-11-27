import time
import json
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from preprocessing import build_preprocessor

from train_baseline import (
    load_model_data,
    evaluate_model,
    METRICS_DIR,
    RANDOM_STATE
)


# --------------------------------------------------
# 1. Cross-validation configuration
# --------------------------------------------------

CV_FOLDS = 5

cv_strategy = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Primary and secondary evaluation metrics
SCORING = {
    "AP": "average_precision",
    "ROC_AUC": "roc_auc",
    "Macro_F1": "f1_macro"
}


# --------------------------------------------------
# 2. Define model pipelines and search spaces
# --------------------------------------------------

def build_search_configurations():

    # Logistic Regression pipeline
    lr_pipeline = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                solver="lbfgs",
                penalty="l2",
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )

    ])

    # Logistic Regression hyperparameters
    lr_params = {

        "classifier__C": [
            0.01, 0.1, 1, 10
        ],

        "classifier__class_weight": [
            None, "balanced"
        ]

    }

    # Random Forest pipeline
    rf_pipeline = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=False
            )
        ),

        (
            "classifier",
            RandomForestClassifier(
                max_features="sqrt",
                bootstrap=True,
                random_state=RANDOM_STATE,

                # Avoid nested parallel processing
                n_jobs=1
            )
        )

    ])

    # Random Forest hyperparameters
    rf_params = {

        "classifier__n_estimators": [
            100, 200
        ],

        "classifier__max_depth": [
            4, 6, 8, 10
        ],

        "classifier__min_samples_leaf": [
            5, 15, 30
        ],

        "classifier__min_samples_split": [
            10, 30
        ],

        "classifier__class_weight": [
            None, "balanced"
        ]

    }

    return {

        "Tuned_Logistic_Regression": (
            lr_pipeline,
            lr_params
        ),

        "Tuned_Random_Forest": (
            rf_pipeline,
            rf_params
        )

    }


# --------------------------------------------------
# 3. Perform hyperparameter optimization
# --------------------------------------------------

def tune_models(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    configurations = build_search_configurations()

    tuning_summary = []
    evaluation_results = []
    cv_results_list = []
    best_parameters = {}

    for model_name, config in configurations.items():

        pipeline, param_grid = config

        print("\n" + "=" * 70)
        print(f"TUNING MODEL: {model_name}")
        print("=" * 70)

        # Calculate number of configurations
        total_configs = 1

        for values in param_grid.values():
            total_configs *= len(values)

        print(
            f"Parameter Configurations: "
            f"{total_configs}"
        )

        print(f"CV Folds: {CV_FOLDS}")

        print(
            f"Total CV Fits: "
            f"{total_configs * CV_FOLDS}"
        )

        # Configure GridSearchCV
        search = GridSearchCV(

            estimator=pipeline,

            param_grid=param_grid,

            scoring=SCORING,

            # Select configuration using AP
            refit="AP",

            cv=cv_strategy,

            # Limit parallel jobs
            n_jobs=2,

            verbose=1,

            return_train_score=True,

            error_score="raise"

        )

        # Measure total optimization time
        start_time = time.perf_counter()

        # Use training data only for tuning
        search.fit(X_train, y_train)

        tuning_time = (
            time.perf_counter() - start_time
        )

        # Best pipeline refitted on training data
        best_model = search.best_estimator_

        best_index = search.best_index_

        results = search.cv_results_

        # Extract best CV performance
        cv_train_ap = results[
            "mean_train_AP"
        ][best_index]

        cv_validation_ap = results[
            "mean_test_AP"
        ][best_index]

        cv_ap_std = results[
            "std_test_AP"
        ][best_index]

        cv_roc_auc = results[
            "mean_test_ROC_AUC"
        ][best_index]

        cv_macro_f1 = results[
            "mean_test_Macro_F1"
        ][best_index]

        # Display best configuration
        print("\nBEST HYPERPARAMETERS")
        print("-" * 70)

        for parameter, value in (
            search.best_params_.items()
        ):

            print(
                f"{parameter:40s}: {value}"
            )

        print("\nCROSS-VALIDATION PERFORMANCE")
        print("-" * 70)

        print(
            f"Mean CV Training AP   : "
            f"{cv_train_ap:.4f}"
        )

        print(
            f"Mean CV Validation AP : "
            f"{cv_validation_ap:.4f}"
        )

        print(
            f"CV AP Std             : "
            f"{cv_ap_std:.4f}"
        )

        print(
            f"CV AP Gap             : "
            f"{cv_train_ap - cv_validation_ap:.4f}"
        )

        print(
            f"Mean CV ROC-AUC       : "
            f"{cv_roc_auc:.4f}"
        )

        print(
            f"Mean CV Macro F1      : "
            f"{cv_macro_f1:.4f}"
        )

        print(
            f"Total Tuning Time     : "
            f"{tuning_time:.2f} seconds"
        )

        print(
            f"Best Model Refit Time : "
            f"{search.refit_time_:.4f} seconds"
        )

        # Evaluate refitted model on training data
        train_metrics = evaluate_model(

            best_model,
            X_train,
            y_train,
            model_name,
            "Train",
            search.refit_time_

        )

        # Evaluate on independent validation data
        validation_metrics = evaluate_model(

            best_model,
            X_validation,
            y_validation,
            model_name,
            "Validation",
            search.refit_time_

        )

        evaluation_results.extend([

            train_metrics,
            validation_metrics

        ])

        # Store best hyperparameters
        best_parameters[model_name] = (
            search.best_params_
        )

        # Store aggregate tuning summary
        tuning_summary.append({

            "Model": model_name,

            "Configurations": total_configs,

            "CV_Folds": CV_FOLDS,

            "CV_Train_AP": cv_train_ap,

            "CV_Validation_AP": cv_validation_ap,

            "CV_AP_Std": cv_ap_std,

            "CV_AP_Gap": (
                cv_train_ap - cv_validation_ap
            ),

            "CV_ROC_AUC": cv_roc_auc,

            "CV_Macro_F1": cv_macro_f1,

            "Tuning_Time_Seconds": tuning_time,

            "Refit_Time_Seconds": (
                search.refit_time_
            )

        })

        # Save complete CV search results
        cv_df = pd.DataFrame(
            search.cv_results_
        )

        cv_df.insert(
            0,
            "Model",
            model_name
        )

        cv_results_list.append(cv_df)

        print("\nHyperparameter Tuning: SUCCESS")

    return (

        pd.DataFrame(tuning_summary),

        pd.DataFrame(evaluation_results),

        pd.concat(
            cv_results_list,
            ignore_index=True
        ),

        best_parameters

    )


# --------------------------------------------------
# 4. Display optimization results
# --------------------------------------------------

def display_results(
    tuning_summary,
    evaluation_results
):

    print("\n" + "=" * 70)
    print("HYPERPARAMETER OPTIMIZATION SUMMARY")
    print("=" * 70)

    print(
        tuning_summary.round(4)
        .to_string(index=False)
    )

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

    # Training results
    train_results = evaluation_results[
        evaluation_results["Dataset"] == "Train"
    ]

    print("\nTUNED MODEL TRAINING PERFORMANCE")
    print("-" * 70)

    print(
        train_results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    # Independent validation results
    validation_results = evaluation_results[
        evaluation_results["Dataset"]
        == "Validation"
    ]

    print("\nTUNED MODEL VALIDATION PERFORMANCE")
    print("-" * 70)

    print(
        validation_results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    # Validation confusion matrices
    print("\nVALIDATION CONFUSION MATRICES")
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


# --------------------------------------------------
# 5. Save aggregate results
# --------------------------------------------------

def save_results(
    tuning_summary,
    evaluation_results,
    cv_results,
    best_parameters
):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tuning_summary.round(6).to_csv(

        METRICS_DIR /
        "hyperparameter_tuning_summary.csv",

        index=False

    )

    evaluation_results.round(6).to_csv(

        METRICS_DIR /
        "tuned_model_metrics.csv",

        index=False

    )

    cv_results.to_csv(

        METRICS_DIR /
        "cross_validation_results.csv",

        index=False

    )

    # Save model configurations for reproducibility
    with open(

        METRICS_DIR /
        "best_hyperparameters.json",

        "w"

    ) as file:

        json.dump(
            best_parameters,
            file,
            indent=4
        )

    print("\nGENERATED REPORTS")
    print("-" * 70)

    print(
        "reports/metrics/"
        "hyperparameter_tuning_summary.csv"
    )

    print(
        "reports/metrics/"
        "tuned_model_metrics.csv"
    )

    print(
        "reports/metrics/"
        "cross_validation_results.csv"
    )

    print(
        "reports/metrics/"
        "best_hyperparameters.json"
    )


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print(
        "CUSTOMER CHURN - "
        "HYPERPARAMETER OPTIMIZATION"
    )
    print("=" * 70)

    # Load training and validation data only
    (
        X_train,
        y_train,
        X_validation,
        y_validation

    ) = load_model_data()

    print(
        f"Training Records   : "
        f"{len(X_train):,}"
    )

    print(
        f"Validation Records : "
        f"{len(X_validation):,}"
    )

    print(f"CV Folds           : {CV_FOLDS}")

    print("Primary Metric     : Average Precision")

    print("Search Method      : GridSearchCV")

    # Execute optimization
    (
        tuning_summary,
        evaluation_results,
        cv_results,
        best_parameters

    ) = tune_models(

        X_train,
        y_train,
        X_validation,
        y_validation

    )

    # Display model performance
    display_results(

        tuning_summary,
        evaluation_results

    )

    # Save aggregate reports
    save_results(

        tuning_summary,
        evaluation_results,
        cv_results,
        best_parameters

    )

    print("\nTest Data Accessed: NO")

    print("Threshold Optimization Performed: NO")

    print("Model Artifacts Serialized: NO")

    print("Final Model Selected: NO")

    print("Hyperparameter Optimization: SUCCESS")

    print("=" * 70)