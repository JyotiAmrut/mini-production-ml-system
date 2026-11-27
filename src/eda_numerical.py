import pandas as pd
import matplotlib

# Use a non-interactive backend for reproducible execution
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from data_pipeline import PROJECT_ROOT


# Define training dataset and report directories
TRAIN_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "X_train.csv"
)

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

NUMERICAL_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


def numerical_analysis(df):

    print("=" * 70)
    print("CUSTOMER CHURN - TRAINING DATA NUMERICAL EDA")
    print("=" * 70)

    print(f"Training Records : {len(df):,}")
    print(f"Numerical Features: {len(NUMERICAL_COLUMNS)}")

    # 1. Generate descriptive statistics
    statistics = (
        df[NUMERICAL_COLUMNS]
        .describe()
        .T
    )

    # Add median and skewness
    statistics["median"] = df[NUMERICAL_COLUMNS].median()
    statistics["skewness"] = df[NUMERICAL_COLUMNS].skew()

    print("\n1. DESCRIPTIVE STATISTICS")
    print("-" * 70)

    print(statistics.round(2).to_string())

    # 2. Identify potential outliers using the IQR method
    outlier_results = []

    for column in NUMERICAL_COLUMNS:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        lower_outliers = int(
            (df[column] < lower_bound).sum()
        )

        upper_outliers = int(
            (df[column] > upper_bound).sum()
        )

        total_outliers = (
            lower_outliers + upper_outliers
        )

        outlier_results.append({

            "Feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower_Bound": lower_bound,
            "Upper_Bound": upper_bound,
            "Lower_Outliers": lower_outliers,
            "Upper_Outliers": upper_outliers,
            "Total_Outliers": total_outliers,
            "Outlier_Pct": (
                total_outliers / len(df) * 100
            )
        })

    outlier_summary = pd.DataFrame(outlier_results)

    print("\n2. IQR OUTLIER ASSESSMENT")
    print("-" * 70)

    print(outlier_summary.round(2).to_string(index=False))

    # 3. Save aggregated numerical statistics
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    statistics.round(4).to_csv(
        METRICS_DIR / "numerical_statistics.csv"
    )

    outlier_summary.round(4).to_csv(
        METRICS_DIR / "outlier_summary.csv",
        index=False
    )

    return statistics, outlier_summary


def generate_numerical_plots(df):

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Apply a consistent chart theme
    sns.set_theme(style="whitegrid")

    # 1. Generate feature distribution plots
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.5)
    )

    for ax, column in zip(axes, NUMERICAL_COLUMNS):

        sns.histplot(
            data=df,
            x=column,
            bins=30,
            kde=True,
            color="#287E94",
            ax=ax
        )

        ax.set_title(column)
        ax.set_ylabel("Customer Count")

    fig.suptitle(
        "Numerical Feature Distributions - Training Data",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "numerical_distributions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 2. Generate boxplots for outlier assessment
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4.5)
    )

    for ax, column in zip(axes, NUMERICAL_COLUMNS):

        sns.boxplot(
            data=df,
            y=column,
            color="#287E94",
            ax=ax
        )

        ax.set_title(column)

    fig.suptitle(
        "Numerical Outlier Assessment - Training Data",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "numerical_boxplots.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n3. GENERATED VISUALIZATIONS")
    print("-" * 70)

    print("reports/figures/numerical_distributions.png")
    print("reports/figures/numerical_boxplots.png")

    print("\n4. GENERATED STATISTICAL REPORTS")
    print("-" * 70)

    print("reports/metrics/numerical_statistics.csv")
    print("reports/metrics/outlier_summary.csv")


if __name__ == "__main__":

    # Load only the training feature dataset
    df = pd.read_csv(TRAIN_DATA_PATH)

    # Perform numerical EDA
    numerical_analysis(df)

    # Generate and save visualizations
    generate_numerical_plots(df)

    print("\nValidation and Test Data Accessed: NO")
    print("Original Dataset Modified: NO")
    print("EDA Status: SUCCESS")
    print("=" * 70)