import time
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor

from train_baseline import (
    load_model_data,
    evaluate_model,
    METRICS_DIR,
    RANDOM_STATE,
    THRESHOLD
)


# Define initial Random Forest configuration
RF_CONFIG = {

    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_state": RANDOM_STATE,
    "n_jobs": 2

}


def build_random_forest_models():

    # Standard Random Forest pipeline
    standard_rf = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=False
            )
        ),

        (
            "classifier",
            RandomForestClassifier(
                **RF_CONFIG,
                class_weight=None
            )
        )

    ])

    # Class-weighted Random Forest pipeline
    weighted_rf = Pipeline([

        (
            "preprocessor",
            build_preprocessor(
                scale_numerical=False
            )
        ),

        (
            "classifier",
            RandomForestClassifier(
                **RF_CONFIG,
                class_weight="balanced"
            )
        )

    ])

    return {

        "Random_Forest": standard_rf,

        "Weighted_Random_Forest": weighted_rf

    }


def train_random_forest_models(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    models = build_random_forest_models()

    all_results = []

    print("\n2. RANDOM FOREST MODEL TRAINING")
    print("-" * 70)

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        # Measure complete pipeline training time
        start_time = time.perf_counter()

        # Fit preprocessing and classifier
        # exclusively on training data
        model.fit(X_train, y_train)

        training_time = (
            time.perf_counter() - start_time
        )

        # Extract trained classifier
        classifier = model.named_steps["classifier"]

        # Report model configuration
        print(
            f"Training Time : "
            f"{training_time:.4f} seconds"
        )

        print(
            f"Number of Trees : "
            f"{len(classifier.estimators_)}"
        )

        print(
            f"Class Weight : "
            f"{classifier.class_weight}"
        )

        # Calculate actual tree depths
        tree_depths = [

            tree.get_depth()

            for tree in classifier.estimators_

        ]

        print(
            f"Average Tree Depth : "
            f"{sum(tree_depths) / len(tree_depths):.2f}"
        )

        print(
            f"Maximum Tree Depth : "
            f"{max(tree_depths)}"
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

        # Evaluate validation performance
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

        print("Training Status: SUCCESS")

    return pd.DataFrame(all_results)


def display_rf_results(results):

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

    # Display training performance
    print("\n3. RANDOM FOREST TRAINING PERFORMANCE")
    print("-" * 70)

    train_results = results[
        results["Dataset"] == "Train"
    ]

    print(
        train_results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    # Display validation performance
    print("\n4. RANDOM FOREST VALIDATION PERFORMANCE")
    print("-" * 70)

    validation_results = results[
        results["Dataset"] == "Validation"
    ]

    print(
        validation_results[metric_columns]
        .round(4)
        .to_string(index=False)
    )

    # Display confusion matrices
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


def compare_all_models(rf_results):

    # Load previously generated baseline metrics
    baseline_path = (
        METRICS_DIR / "baseline_model_metrics.csv"
    )

    if not baseline_path.exists():

        raise FileNotFoundError(
            "Run src/train_baseline.py first."
        )

    baseline_results = pd.read_csv(
        baseline_path
    )

    # Combine baseline and Random Forest results
    combined_results = pd.concat(

        [baseline_results, rf_results],

        ignore_index=True

    )

    # Select validation performance
    validation_ranking = combined_results[
        combined_results["Dataset"] == "Validation"
    ].copy()

    # Rank all models using Average Precision
    validation_ranking = (
        validation_ranking
        .sort_values(
            "Average_Precision",
            ascending=False
        )
        .reset_index(drop=True)
    )

    validation_ranking.insert(

        0,
        "Rank",
        range(1, len(validation_ranking) + 1)

    )

    print("\n6. OVERALL VALIDATION MODEL COMPARISON")
    print("-" * 70)

    print(
        validation_ranking[[

            "Rank",
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "Macro_F1",
            "ROC_AUC",
            "Average_Precision",
            "Training_Time_Seconds"

        ]]
        .round(4)
        .to_string(index=False)
    )

    # Calculate training-validation gaps
    gap_metrics = [

        "Accuracy",
        "Macro_F1",
        "ROC_AUC",
        "Average_Precision"

    ]

    train_metrics = (
        combined_results[
            combined_results["Dataset"] == "Train"
        ]
        .set_index("Model")[gap_metrics]
    )

    validation_metrics = (
        combined_results[
            combined_results["Dataset"] == "Validation"
        ]
        .set_index("Model")[gap_metrics]
    )

    performance_gap = (
        train_metrics - validation_metrics
    )

    performance_gap.columns = [

        f"{col}_Gap"

        for col in performance_gap.columns

    ]

    performance_gap = performance_gap.reset_index()

    print("\n7. OVERFITTING ASSESSMENT")
    print("-" * 70)

    print(
        performance_gap
        .round(4)
        .to_string(index=False)
    )

    # Report current highest-ranked model
    best_model = validation_ranking.iloc[0]

    print("\n8. INITIAL MODEL RANKING")
    print("-" * 70)

    print(
        f"Highest Ranked Model : "
        f"{best_model['Model']}"
    )

    print(
        f"Average Precision : "
        f"{best_model['Average_Precision']:.4f}"
    )

    print(
        f"ROC-AUC : "
        f"{best_model['ROC_AUC']:.4f}"
    )

    print("Final Model Selected: NO")

    # Save aggregate model performance reports
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    rf_results.round(6).to_csv(

        METRICS_DIR / "random_forest_metrics.csv",

        index=False

    )

    combined_results.round(6).to_csv(

        METRICS_DIR / "all_model_metrics.csv",

        index=False

    )

    validation_ranking.round(6).to_csv(

        METRICS_DIR / "model_validation_ranking.csv",

        index=False

    )

    performance_gap.round(6).to_csv(

        METRICS_DIR / "model_generalization_gap.csv",

        index=False

    )


if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - RANDOM FOREST DEVELOPMENT")
    print("=" * 70)

    # Load training and validation datasets only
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

    # Display initial hyperparameters
    print("\n1. RANDOM FOREST CONFIGURATION")
    print("-" * 70)

    for parameter, value in RF_CONFIG.items():

        print(f"{parameter:20s}: {value}")

    # Train both Random Forest models
    rf_results = train_random_forest_models(

        X_train,
        y_train,
        X_validation,
        y_validation

    )

    # Display Random Forest performance
    display_rf_results(rf_results)

    # Compare all five models
    compare_all_models(rf_results)

    print("\n9. GENERATED REPORTS")
    print("-" * 70)

    print("reports/metrics/random_forest_metrics.csv")

    print("reports/metrics/all_model_metrics.csv")

    print("reports/metrics/model_validation_ranking.csv")

    print("reports/metrics/model_generalization_gap.csv")

    print("\nTest Data Accessed: NO")
    print("Hyperparameter Tuning Performed: NO")
    print("Threshold Optimization Performed: NO")
    print("Model Artifacts Serialized: NO")
    print("Random Forest Development: SUCCESS")
    print("=" * 70)