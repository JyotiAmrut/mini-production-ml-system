import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency
from sklearn.linear_model import LinearRegression

from data_pipeline import PROJECT_ROOT

from eda_categorical import (
    load_training_data,
    CATEGORICAL_COLUMNS
)


# Define output directories
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


NUMERICAL_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


def numerical_correlation(df):

    columns = NUMERICAL_COLUMNS + ["Churn"]

    # Calculate Pearson correlation
    pearson = df[columns].corr(
        method="pearson"
    )

    # Calculate Spearman correlation
    spearman = df[columns].corr(
        method="spearman"
    )

    print("\n1. PEARSON CORRELATION")
    print("-" * 70)

    print(pearson.round(4).to_string())

    print("\n2. SPEARMAN CORRELATION")
    print("-" * 70)

    print(spearman.round(4).to_string())

    # Compare numerical associations with target
    target_summary = pd.DataFrame({

        "Pearson": pearson["Churn"].drop("Churn"),

        "Spearman": spearman["Churn"].drop("Churn")

    })

    print("\n3. NUMERICAL ASSOCIATION WITH CHURN")
    print("-" * 70)

    print(target_summary.round(4).to_string())

    return pearson, spearman, target_summary


def calculate_vif(df):

    # VIF measures how strongly each numerical
    # feature is explained by other numerical features
    X = df[NUMERICAL_COLUMNS]

    results = []

    for column in NUMERICAL_COLUMNS:

        # Treat the selected feature as the response
        y = X[column]

        # Use remaining numerical features as predictors
        predictors = X.drop(columns=[column])

        model = LinearRegression()

        model.fit(predictors, y)

        r_squared = model.score(predictors, y)

        # Avoid division by zero
        if r_squared >= 1 - 1e-12:

            vif = np.inf

        else:

            vif = 1 / (1 - r_squared)

        results.append({

            "Feature": column,

            "R_Squared": r_squared,

            "VIF": vif

        })

    vif_summary = pd.DataFrame(results)

    print("\n4. VARIANCE INFLATION FACTOR")
    print("-" * 70)

    print(
        vif_summary
        .round(4)
        .to_string(index=False)
    )

    return vif_summary


def cramers_v(x, y):

    # Create contingency table
    contingency = pd.crosstab(x, y)

    rows, columns = contingency.shape

    n = contingency.to_numpy().sum()

    # Association is undefined for constant variables
    if n <= 1 or rows <= 1 or columns <= 1:

        return np.nan

    # Calculate chi-square statistic
    chi2 = chi2_contingency(
        contingency,
        correction=False
    )[0]

    phi_squared = chi2 / n

    # Apply finite-sample bias correction
    phi_corrected = max(

        0,

        phi_squared
        - ((columns - 1) * (rows - 1)) / (n - 1)

    )

    rows_corrected = (
        rows - ((rows - 1) ** 2) / (n - 1)
    )

    columns_corrected = (
        columns - ((columns - 1) ** 2) / (n - 1)
    )

    denominator = min(

        rows_corrected - 1,

        columns_corrected - 1

    )

    if denominator <= 0:

        return np.nan

    return np.sqrt(
        phi_corrected / denominator
    )


def categorical_association(df):

    columns = CATEGORICAL_COLUMNS + ["Churn"]

    association_matrix = pd.DataFrame(

        np.eye(len(columns)),

        index=columns,

        columns=columns

    )

    # Calculate pairwise categorical associations
    for i, column1 in enumerate(columns):

        for j in range(i + 1, len(columns)):

            column2 = columns[j]

            association = cramers_v(
                df[column1],
                df[column2]
            )

            association_matrix.loc[
                column1, column2
            ] = association

            association_matrix.loc[
                column2, column1
            ] = association

    # Extract association with target
    target_association = (

        association_matrix["Churn"]

        .drop("Churn")

        .sort_values(ascending=False)

        .rename("Cramers_V")

        .reset_index()

        .rename(columns={"index": "Feature"})

    )

    print("\n5. CATEGORICAL ASSOCIATION WITH CHURN")
    print("-" * 70)

    print(
        target_association
        .round(4)
        .to_string(index=False)
    )

    # Identify strongly associated categorical pairs
    strong_pairs = []

    for i, column1 in enumerate(
        CATEGORICAL_COLUMNS
    ):

        for column2 in CATEGORICAL_COLUMNS[i + 1:]:

            value = association_matrix.loc[
                column1, column2
            ]

            if value >= 0.70:

                strong_pairs.append({

                    "Feature_1": column1,

                    "Feature_2": column2,

                    "Cramers_V": value

                })

    strong_pairs = pd.DataFrame(

        strong_pairs,

        columns=[
            "Feature_1",
            "Feature_2",
            "Cramers_V"
        ]

    ).sort_values(

        "Cramers_V",

        ascending=False

    )

    print("\n6. STRONG CATEGORICAL ASSOCIATIONS")
    print("-" * 70)

    print("Screening Threshold: Cramer's V >= 0.70")

    print(
        strong_pairs
        .round(4)
        .to_string(index=False)
    )

    return (
        association_matrix,
        target_association,
        strong_pairs
    )


def generate_correlation_plots(
    pearson,
    spearman,
    association_matrix
):

    sns.set_theme(style="white")

    # Numerical correlation heatmaps
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, matrix, title in zip(

        axes,

        [pearson, spearman],

        ["Pearson Correlation", "Spearman Correlation"]

    ):

        sns.heatmap(

            matrix,

            annot=True,

            fmt=".2f",

            cmap="RdBu_r",

            vmin=-1,

            vmax=1,

            center=0,

            square=True,

            linewidths=0.5,

            ax=ax

        )

        ax.set_title(
            title,
            fontweight="bold"
        )

    fig.suptitle(

        "Numerical Correlation Analysis - Training Data",

        fontsize=15,

        fontweight="bold"

    )

    plt.tight_layout()

    fig.savefig(

        FIGURE_DIR / "numerical_correlation.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)

    # Categorical association heatmap
    fig, ax = plt.subplots(
        figsize=(14, 12)
    )

    sns.heatmap(

        association_matrix,

        annot=True,

        fmt=".2f",

        cmap="YlGnBu",

        vmin=0,

        vmax=1,

        square=True,

        linewidths=0.3,

        annot_kws={"size": 8},

        ax=ax

    )

    ax.set_title(

        "Categorical Association - Cramer's V",

        fontsize=15,

        fontweight="bold"

    )

    plt.tight_layout()

    fig.savefig(

        FIGURE_DIR / "categorical_association.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)


if __name__ == "__main__":

    print("=" * 70)
    print("CUSTOMER CHURN - CORRELATION ANALYSIS")
    print("=" * 70)

    # Load only training features and target
    df = load_training_data()

    print(f"Training Records: {len(df):,}")

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Numerical correlation
    pearson, spearman, target_summary = (
        numerical_correlation(df)
    )

    # Numerical multicollinearity
    vif_summary = calculate_vif(df)

    # Categorical association
    association_matrix, target_association, strong_pairs = (
        categorical_association(df)
    )

    # Save aggregated results
    reports = {

        "pearson_correlation": pearson,

        "spearman_correlation": spearman,

        "numerical_target_association": target_summary,

        "categorical_association_matrix": association_matrix

    }

    for name, report in reports.items():

        report.round(4).to_csv(
            METRICS_DIR / f"{name}.csv"
        )

    vif_summary.round(4).to_csv(

        METRICS_DIR / "vif_summary.csv",

        index=False

    )

    target_association.round(4).to_csv(

        METRICS_DIR / "categorical_target_association.csv",

        index=False

    )

    strong_pairs.round(4).to_csv(

        METRICS_DIR / "strong_categorical_associations.csv",

        index=False

    )

    # Generate heatmaps
    generate_correlation_plots(

        pearson,

        spearman,

        association_matrix

    )

    print("\n7. GENERATED VISUALIZATIONS")
    print("-" * 70)

    print("reports/figures/numerical_correlation.png")

    print("reports/figures/categorical_association.png")

    print("\nValidation and Test Data Accessed: NO")
    print("Features Removed: NO")
    print("Correlation Analysis Status: SUCCESS")
    print("=" * 70)