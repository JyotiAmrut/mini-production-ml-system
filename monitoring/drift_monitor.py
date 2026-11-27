import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_STATE = 42

REFERENCE_SIZE = 3000

PSI_WARNING = 0.10

PSI_CRITICAL = 0.25

KS_ALPHA = 0.05

EPSILON = 1e-6

NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

SCORE_FEATURE = "Churn_Score"


# --------------------------------------------------
# 2. Load training data and verified model
# --------------------------------------------------

def load_resources():

    from serving.app import load_model_artifacts

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv"
    )

    model, metadata, _ = load_model_artifacts()

    expected_features = list(
        model.feature_names_in_
    )

    if set(X_train.columns) != set(expected_features):

        raise ValueError(
            "Training feature schema mismatch."
        )

    X_train = X_train[expected_features]

    if len(X_train) != 4930:

        raise ValueError(
            "Unexpected training population size."
        )

    print("\nRESOURCE VERIFICATION")

    print("-" * 75)

    print(f"Training Records: {len(X_train)}")

    print(f"Input Features: {X_train.shape[1]}")

    print(
        f"Model Version: "
        f"{metadata['model_version']}"
    )

    print("Artifact Verification: PASS")

    return X_train, model, metadata


# --------------------------------------------------
# 3. Create non-overlapping monitoring populations
# --------------------------------------------------

def create_populations(X_train):

    shuffled = X_train.sample(
        frac=1,
        random_state=RANDOM_STATE
    )

    reference = shuffled.iloc[
        :REFERENCE_SIZE
    ].copy()

    current = shuffled.iloc[
        REFERENCE_SIZE:
    ].copy()

    overlap = reference.index.intersection(
        current.index
    )

    if len(overlap) != 0:

        raise ValueError(
            "Reference and current populations overlap."
        )

    print("\nMONITORING POPULATIONS")

    print("-" * 75)

    print(f"Reference Records: {len(reference)}")

    print(f"Current Records: {len(current)}")

    print(f"Overlapping Records: {len(overlap)}")

    return (
        reference.reset_index(drop=True),
        current.reset_index(drop=True)
    )


# --------------------------------------------------
# 4. Introduce controlled artificial drift
# --------------------------------------------------

def simulate_drift(current):

    drifted = current.copy(deep=True)

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    # Simulate a younger customer portfolio
    drifted["tenure"] = np.rint(
        drifted["tenure"] * 0.60
    ).astype(int)

    # Simulate higher monthly charges
    drifted["MonthlyCharges"] = (
        drifted["MonthlyCharges"] * 1.20
    ).round(2)

    # Approximate accumulated charges after the changes
    drifted["TotalCharges"] = (
        drifted["tenure"]
        * drifted["MonthlyCharges"]
    ).round(2)

    # Change contract type for 40% of customers
    contract_indices = rng.choice(
        drifted.index,
        size=int(len(drifted) * 0.40),
        replace=False
    )

    drifted.loc[
        contract_indices,
        "Contract"
    ] = "Month-to-month"

    # Introduce a previously unseen payment method
    payment_indices = rng.choice(
        drifted.index,
        size=int(len(drifted) * 0.15),
        replace=False
    )

    drifted.loc[
        payment_indices,
        "PaymentMethod"
    ] = "Digital wallet"

    # Introduce missing categorical values
    missing_indices = rng.choice(
        drifted.index,
        size=int(len(drifted) * 0.10),
        replace=False
    )

    drifted.loc[
        missing_indices,
        "TechSupport"
    ] = np.nan

    print("\nSIMULATED DRIFT CONFIGURATION")

    print("-" * 75)

    print("Tenure multiplier: 0.60")

    print("Monthly charges multiplier: 1.20")

    print(
        f"Contract records selected: "
        f"{len(contract_indices)}"
    )

    print(
        f"New payment method records: "
        f"{len(payment_indices)}"
    )

    print(
        f"Missing tech support records: "
        f"{len(missing_indices)}"
    )

    return drifted


# --------------------------------------------------
# 5. Calculate model prediction scores
# --------------------------------------------------

def add_prediction_scores(data, model):

    result = data.copy()

    model_input = result[
        list(model.feature_names_in_)
    ]

    probabilities = model.predict_proba(
        model_input
    )[:, 1]

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite prediction scores."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise ValueError(
            "Prediction scores outside valid range."
        )

    result[SCORE_FEATURE] = probabilities

    return result


# --------------------------------------------------
# 6. Calculate PSI from population counts
# --------------------------------------------------

def calculate_psi(
    reference_counts,
    current_counts
):

    reference_counts = np.asarray(
        reference_counts,
        dtype=float
    )

    current_counts = np.asarray(
        current_counts,
        dtype=float
    )

    reference_pct = (
        reference_counts
        / reference_counts.sum()
    )

    current_pct = (
        current_counts
        / current_counts.sum()
    )

    # Avoid log(0) and division by zero
    reference_pct = np.maximum(
        reference_pct,
        EPSILON
    )

    current_pct = np.maximum(
        current_pct,
        EPSILON
    )

    # Normalize smoothed distributions
    reference_pct /= reference_pct.sum()

    current_pct /= current_pct.sum()

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(
            current_pct / reference_pct
        )
    )

    return float(psi)


# --------------------------------------------------
# 7. Numerical PSI using reference quantile bins
# --------------------------------------------------

def numerical_psi(reference, current):

    reference = pd.to_numeric(
        reference,
        errors="raise"
    )

    current = pd.to_numeric(
        current,
        errors="raise"
    )

    ref_valid = reference.dropna()

    cur_valid = current.dropna()

    if ref_valid.empty:

        raise ValueError(
            "Empty numerical reference population."
        )

    # Define bins using reference data only
    edges = np.unique(
        np.quantile(
            ref_valid,
            np.linspace(0, 1, 11)
        )
    )

    if len(edges) < 2:

        constant = float(ref_valid.iloc[0])

        edges = np.array([
            -np.inf,
            constant,
            np.inf
        ])

    else:

        # Capture values outside reference range
        edges[0] = -np.inf

        edges[-1] = np.inf

    reference_counts = np.histogram(
        ref_valid,
        bins=edges
    )[0]

    current_counts = np.histogram(
        cur_valid,
        bins=edges
    )[0]

    # Include missing values as a separate bin
    reference_counts = np.append(
        reference_counts,
        reference.isna().sum()
    )

    current_counts = np.append(
        current_counts,
        current.isna().sum()
    )

    return calculate_psi(
        reference_counts,
        current_counts
    )


# --------------------------------------------------
# 8. Categorical PSI
# --------------------------------------------------

def categorical_psi(reference, current):

    reference = (
        reference.astype("string")
        .fillna("__MISSING__")
    )

    current = (
        current.astype("string")
        .fillna("__MISSING__")
    )

    # Include categories from both populations
    categories = sorted(
        set(reference.unique())
        | set(current.unique())
    )

    reference_counts = (
        reference.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    current_counts = (
        current.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy()
    )

    return calculate_psi(
        reference_counts,
        current_counts
    )


# --------------------------------------------------
# 9. PSI severity classification
# --------------------------------------------------

def classify_psi(psi):

    if psi >= PSI_CRITICAL:

        return "CRITICAL"

    if psi >= PSI_WARNING:

        return "WARNING"

    return "STABLE"


# --------------------------------------------------
# 10. Holm multiple-testing correction
# --------------------------------------------------

def holm_adjustment(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    n_tests = len(p_values)

    if n_tests == 0:

        return p_values

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        sorted_p * (
            n_tests - np.arange(n_tests)
        )
    )

    adjusted_sorted = np.minimum(
        adjusted_sorted,
        1.0
    )

    adjusted = np.empty(n_tests)

    adjusted[order] = adjusted_sorted

    return adjusted


# --------------------------------------------------
# 11. Calculate feature-level drift
# --------------------------------------------------

def assess_drift(
    reference,
    current,
    scenario,
    known_categories
):

    results = []

    numerical_columns = (
        NUMERICAL_FEATURES
        + [SCORE_FEATURE]
    )

    for feature in reference.columns:

        ref = reference[feature]

        cur = current[feature]

        reference_missing = float(
            ref.isna().mean()
        )

        current_missing = float(
            cur.isna().mean()
        )

        ks_statistic = None

        ks_p_value = None

        unseen_rate = None

        if feature in numerical_columns:

            feature_type = (
                "Model Output"
                if feature == SCORE_FEATURE
                else "Numerical"
            )

            psi = numerical_psi(
                ref,
                cur
            )

            # KS excludes missing values
            if (
                ref.notna().any()
                and cur.notna().any()
            ):

                ks_result = ks_2samp(
                    ref.dropna(),
                    cur.dropna(),
                    alternative="two-sided",
                    method="asymp"
                )

                ks_statistic = float(
                    ks_result.statistic
                )

                ks_p_value = float(
                    ks_result.pvalue
                )

        else:

            feature_type = "Categorical"

            psi = categorical_psi(
                ref,
                cur
            )

            # Compare against fitted encoder categories
            known_values = known_categories[
                feature
            ]

            non_missing = cur.notna()

            unseen = (
                non_missing
                & ~cur.isin(known_values)
            )

            # Denominator: all current records
            unseen_rate = float(
                unseen.mean()
            )

        results.append({
            "Scenario": scenario,
            "Feature": feature,
            "Feature_Type": feature_type,
            "PSI": psi,
            "PSI_Status": classify_psi(psi),
            "KS_Statistic": ks_statistic,
            "KS_P_Value": ks_p_value,
            "Reference_Missing_Rate": (
                reference_missing
            ),
            "Current_Missing_Rate": (
                current_missing
            ),
            "Missing_Rate_Change": (
                current_missing
                - reference_missing
            ),
            "Unseen_Category_Rate": unseen_rate
        })

    results = pd.DataFrame(results)

    # Correct KS p-values within each scenario
    valid_ks = results["KS_P_Value"].notna()

    results["KS_Adjusted_P_Value"] = np.nan

    results.loc[
        valid_ks,
        "KS_Adjusted_P_Value"
    ] = holm_adjustment(
        results.loc[
            valid_ks,
            "KS_P_Value"
        ].to_numpy()
    )

    results["KS_Status"] = "NOT_APPLICABLE"

    results.loc[
        valid_ks,
        "KS_Status"
    ] = np.where(
        results.loc[
            valid_ks,
            "KS_Adjusted_P_Value"
        ] < KS_ALPHA,
        "SIGNIFICANT",
        "NOT_SIGNIFICANT"
    )

    return results


# --------------------------------------------------
# 12. Extract fitted categorical encoder vocabulary
# --------------------------------------------------

def get_known_categories(model):

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    categorical_pipeline = (
        preprocessor.named_transformers_[
            "categorical"
        ]
    )

    encoder = categorical_pipeline.named_steps[
        "encoder"
    ]

    categorical_features = next(
        columns
        for name, transformer, columns
        in preprocessor.transformers_
        if name == "categorical"
    )

    return {
        feature: categories.tolist()
        for feature, categories in zip(
            categorical_features,
            encoder.categories_
        )
    }


# --------------------------------------------------
# 13. Summarize prediction distribution changes
# --------------------------------------------------

def summarize_predictions(
    reference,
    control,
    drifted,
    threshold
):

    rows = []

    for name, data in [
        ("Reference", reference),
        ("Control", control),
        ("Simulated Drift", drifted)
    ]:

        scores = data[SCORE_FEATURE]

        rows.append({
            "Population": name,
            "Records": len(data),
            "Mean_Churn_Score": float(
                scores.mean()
            ),
            "Median_Churn_Score": float(
                scores.median()
            ),
            "Std_Churn_Score": float(
                scores.std()
            ),
            "Flagged_Customers": int(
                (scores >= threshold).sum()
            ),
            "Flagged_Rate": float(
                (scores >= threshold).mean()
            ),
            "Decision_Threshold": threshold
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 14. Build aggregate monitoring summary
# --------------------------------------------------

def build_summary(
    results,
    prediction_summary,
    metadata,
    reference_size,
    current_size
):

    scenario_summary = {}

    for scenario, group in results.groupby(
        "Scenario",
        sort=False
    ):

        features = group[
            group["Feature"] != SCORE_FEATURE
        ]

        score = group[
            group["Feature"] == SCORE_FEATURE
        ].iloc[0]

        scenario_summary[scenario] = {
            "input_features_monitored": len(features),

            "stable_features": int(
                (features["PSI_Status"] == "STABLE")
                .sum()
            ),

            "warning_features": int(
                (features["PSI_Status"] == "WARNING")
                .sum()
            ),

            "critical_features": int(
                (features["PSI_Status"] == "CRITICAL")
                .sum()
            ),

            "critical_feature_names": (
                features.loc[
                    features["PSI_Status"] == "CRITICAL",
                    "Feature"
                ].tolist()
            ),

            "ks_significant_features": (
                features.loc[
                    features["KS_Status"] == "SIGNIFICANT",
                    "Feature"
                ].tolist()
            ),

            "maximum_feature_psi": float(
                features["PSI"].max()
            ),

            "score_psi": float(
                score["PSI"]
            ),

            "score_psi_status": score["PSI_Status"],

            "score_ks_statistic": float(
                score["KS_Statistic"]
            ),

            "score_ks_adjusted_p_value": float(
                score["KS_Adjusted_P_Value"]
            ),

            "score_ks_status": score["KS_Status"]
        }

    return {
        "model_version": metadata["model_version"],

        "monitoring_type": (
            "Controlled drift simulation"
        ),

        "data_source": (
            "Non-overlapping training data subsets"
        ),

        "reference_records": reference_size,

        "current_records": current_size,

        "random_state": RANDOM_STATE,

        "psi_warning_threshold": PSI_WARNING,

        "psi_critical_threshold": PSI_CRITICAL,

        "ks_alpha": KS_ALPHA,

        "ks_multiple_testing_correction": "Holm",

        "psi_smoothing_epsilon": EPSILON,

        "scenario_summary": scenario_summary,

        "prediction_summary": (
            prediction_summary.to_dict(
                orient="records"
            )
        )
    }


# --------------------------------------------------
# 15. Save aggregate reports
# --------------------------------------------------

def save_reports(
    results,
    prediction_summary,
    summary
):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        METRICS_DIR / "drift_feature_results.csv",
        index=False
    )

    prediction_summary.to_csv(
        METRICS_DIR / "drift_prediction_summary.csv",
        index=False
    )

    with open(
        METRICS_DIR / "drift_monitoring_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )


# --------------------------------------------------
# 16. Generate drift visualizations
# --------------------------------------------------

def create_visualizations(
    results,
    reference,
    control,
    drifted,
    threshold
):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Figure 1: Feature PSI comparison
    comparison = results.pivot(
        index="Feature",
        columns="Scenario",
        values="PSI"
    )

    comparison = comparison.sort_values(
        "Simulated Drift"
    )

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    comparison[
        ["Control", "Simulated Drift"]
    ].plot(
        kind="barh",
        ax=ax,
        color=["#2878B5", "#D97706"]
    )

    ax.axvline(
        PSI_WARNING,
        color="#E5A33D",
        linestyle="--",
        label="Warning: 0.10"
    )

    ax.axvline(
        PSI_CRITICAL,
        color="#DC2626",
        linestyle="--",
        label="Critical: 0.25"
    )

    ax.set_title(
        "Population Stability Index by Feature"
    )

    ax.set_xlabel(
        "Population Stability Index (PSI)"
    )

    ax.set_ylabel("Feature")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "drift_psi_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 2: Numerical feature distributions
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    for ax, feature in zip(
        axes,
        NUMERICAL_FEATURES
    ):

        bins = np.histogram_bin_edges(
            pd.concat([
                reference[feature],
                control[feature],
                drifted[feature]
            ]).dropna(),
            bins=30
        )

        for data, label, color in [
            (
                reference,
                "Reference",
                "#2878B5"
            ),
            (
                control,
                "Control",
                "#59A14F"
            ),
            (
                drifted,
                "Simulated Drift",
                "#D97706"
            )
        ]:

            ax.hist(
                data[feature].dropna(),
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                color=color,
                label=label
            )

        ax.set_title(feature)

        ax.set_xlabel("Feature Value")

        ax.set_ylabel("Density")

        ax.legend(fontsize=8)

    fig.suptitle(
        "Numerical Feature Distribution Drift"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "drift_numerical_distributions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 3: Model output distribution
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    score_bins = np.linspace(
        0, 1, 31
    )

    for data, label, color in [
        (
            reference,
            "Reference",
            "#2878B5"
        ),
        (
            control,
            "Control",
            "#59A14F"
        ),
        (
            drifted,
            "Simulated Drift",
            "#D97706"
        )
    ]:

        ax.hist(
            data[SCORE_FEATURE],
            bins=score_bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=color,
            label=label
        )

    ax.axvline(
        threshold,
        color="#DC2626",
        linestyle="--",
        label=(
            f"Decision threshold: "
            f"{threshold:.4f}"
        )
    )

    ax.set_title(
        "Churn Prediction Score Distribution Drift"
    )

    ax.set_xlabel("Churn Score")

    ax.set_ylabel("Density")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "drift_prediction_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 17. Display monitoring results
# --------------------------------------------------

def display_results(
    results,
    prediction_summary,
    summary
):

    columns = [
        "Feature",
        "PSI",
        "PSI_Status",
        "KS_Statistic",
        "KS_Adjusted_P_Value",
        "KS_Status",
        "Current_Missing_Rate",
        "Unseen_Category_Rate"
    ]

    for scenario, group in results.groupby(
        "Scenario",
        sort=False
    ):

        print("\n" + "=" * 100)

        print(scenario.upper())

        print("=" * 100)

        print(
            group.sort_values(
                "PSI",
                ascending=False
            )[columns]
            .round(4)
            .to_string(index=False)
        )

    print("\nPREDICTION DISTRIBUTION SUMMARY")

    print("-" * 100)

    print(
        prediction_summary
        .round(4)
        .to_string(index=False)
    )

    print("\nCONSOLIDATED DRIFT SUMMARY")

    print("-" * 100)

    print(
        json.dumps(
            summary["scenario_summary"],
            indent=4
        )
    )

    print("\nReports and figures saved successfully.")


# --------------------------------------------------
# 18. Main execution
# --------------------------------------------------

def main():

    X_train, model, metadata = load_resources()

    reference, control = create_populations(
        X_train
    )

    drifted = simulate_drift(
        control
    )

    known_categories = get_known_categories(
        model
    )

    reference = add_prediction_scores(
        reference,
        model
    )

    control = add_prediction_scores(
        control,
        model
    )

    drifted = add_prediction_scores(
        drifted,
        model
    )

    control_results = assess_drift(
        reference,
        control,
        "Control",
        known_categories
    )

    drift_results = assess_drift(
        reference,
        drifted,
        "Simulated Drift",
        known_categories
    )

    results = pd.concat(
        [
            control_results,
            drift_results
        ],
        ignore_index=True
    )

    threshold = metadata[
        "decision_threshold"
    ]

    prediction_summary = summarize_predictions(
        reference,
        control,
        drifted,
        threshold
    )

    summary = build_summary(
        results,
        prediction_summary,
        metadata,
        len(reference),
        len(control)
    )

    save_reports(
        results,
        prediction_summary,
        summary
    )

    create_visualizations(
        results,
        reference,
        control,
        drifted,
        threshold
    )

    display_results(
        results,
        prediction_summary,
        summary
    )


if __name__ == "__main__":

    main()