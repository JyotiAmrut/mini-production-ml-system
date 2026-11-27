import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from data_pipeline import PROJECT_ROOT
from eda_categorical import load_training_data


# Define output directories
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


NUMERICAL_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# Define business-oriented analytical bands
BAND_CONFIG = {

    "tenure": {
        "bins": [
            -np.inf, 6, 12, 24, 36,
            48, 60, np.inf
        ],
        "labels": [
            "0-6", "7-12", "13-24",
            "25-36", "37-48",
            "49-60", "61+"
        ]
    },

    "MonthlyCharges": {
        "bins": [
            -np.inf, 30, 50, 70,
            90, 110, np.inf
        ],
        "labels": [
            "0-30", ">30-50", ">50-70",
            ">70-90", ">90-110", ">110"
        ]
    },

    "TotalCharges": {
        "bins": [
            -np.inf, 500, 1000, 2000,
            4000, 6000, np.inf
        ],
        "labels": [
            "0-500", ">500-1000",
            ">1000-2000", ">2000-4000",
            ">4000-6000", ">6000"
        ]
    }
}


def numerical_churn_statistics(df):

    print("=" * 70)
    print("CUSTOMER CHURN - NUMERICAL CHURN ANALYSIS")
    print("=" * 70)

    print(f"Training Records    : {len(df):,}")
    print(f"Baseline Churn Rate : {df['Churn'].mean():.2%}")

    all_statistics = []

    # Compare numerical statistics by churn status
    for column in NUMERICAL_COLUMNS:

        summary = (
            df.groupby("Churn")[column]
            .agg(
                Count="count",
                Mean="mean",
                Median="median",
                Std="std",
                Minimum="min",
                Maximum="max"
            )
            .reset_index()
        )

        summary.insert(0, "Feature", column)

        summary["Churn_Status"] = (
            summary["Churn"]
            .map({
                0: "Non-Churn",
                1: "Churn"
            })
        )

        all_statistics.append(summary)

        print(f"\nFEATURE: {column}")
        print("-" * 70)

        print(
            summary[[
                "Churn_Status",
                "Count",
                "Mean",
                "Median",
                "Std",
                "Minimum",
                "Maximum"
            ]]
            .round(2)
            .to_string(index=False)
        )

    statistics = pd.concat(
        all_statistics,
        ignore_index=True
    )

    return statistics


def numerical_band_analysis(df):

    total_customers = len(df)
    total_churn = df["Churn"].sum()
    baseline_rate = df["Churn"].mean()

    all_results = []

    print("\nNUMERICAL BAND-WISE CHURN ANALYSIS")
    print("=" * 70)

    for column, config in BAND_CONFIG.items():

        # Create a temporary analytical band
        band = pd.cut(
            df[column],
            bins=config["bins"],
            labels=config["labels"],
            include_lowest=True
        )

        # Aggregate customer and churn counts
        summary = (
            df.assign(Band=band)
            .groupby("Band", observed=True)["Churn"]
            .agg(
                Customer_Count="size",
                Churn_Count="sum"
            )
            .reset_index()
        )

        summary.insert(0, "Feature", column)

        summary["Non_Churn_Count"] = (
            summary["Customer_Count"]
            - summary["Churn_Count"]
        )

        summary["Population_Pct"] = (
            summary["Customer_Count"]
            / total_customers * 100
        )

        summary["Churn_Rate_Pct"] = (
            summary["Churn_Count"]
            / summary["Customer_Count"] * 100
        )

        summary["Churn_Contribution_Pct"] = (
            summary["Churn_Count"]
            / total_churn * 100
        )

        summary["Churn_Lift"] = (
            summary["Churn_Rate_Pct"]
            / (baseline_rate * 100)
        )

        # Validate customer and churn count preservation
        if summary["Customer_Count"].sum() != total_customers:

            raise ValueError(
                f"Customer count mismatch for {column}"
            )

        if summary["Churn_Count"].sum() != total_churn:

            raise ValueError(
                f"Churn count mismatch for {column}"
            )

        all_results.append(summary)

        print(f"\nFEATURE: {column}")
        print("-" * 70)

        print(
            summary[[
                "Band",
                "Customer_Count",
                "Churn_Count",
                "Churn_Rate_Pct",
                "Churn_Contribution_Pct",
                "Churn_Lift"
            ]]
            .round(2)
            .to_string(index=False)
        )

    band_summary = pd.concat(
        all_results,
        ignore_index=True
    )

    return band_summary


def generate_churn_boxplots(df):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    # Create readable target labels
    plot_data = df.copy()

    plot_data["Churn_Status"] = (
        plot_data["Churn"]
        .map({
            0: "Non-Churn",
            1: "Churn"
        })
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, column in zip(
        axes,
        NUMERICAL_COLUMNS
    ):

        sns.boxplot(
            data=plot_data,
            x="Churn_Status",
            y=column,
            hue="Churn_Status",
            order=["Non-Churn", "Churn"],
            palette={
                "Non-Churn": "#287E94",
                "Churn": "#D97706"
            },
            legend=False,
            ax=ax
        )

        ax.set_title(
            column,
            fontweight="bold"
        )

        ax.set_xlabel("")

    fig.suptitle(
        "Numerical Features by Churn Status - Training Data",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "numerical_churn_boxplots.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def generate_band_churn_plots(df, band_summary):

    sns.set_theme(style="whitegrid")

    baseline_rate = df["Churn"].mean() * 100

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 13)
    )

    for ax, column in zip(
        axes,
        NUMERICAL_COLUMNS
    ):

        plot_data = band_summary[
            band_summary["Feature"] == column
        ].copy()

        # Highlight above-baseline churn rates
        colors = [
            "#D97706" if rate > baseline_rate
            else "#287E94"
            for rate in plot_data["Churn_Rate_Pct"]
        ]

        bars = ax.bar(
            plot_data["Band"].astype(str),
            plot_data["Churn_Rate_Pct"],
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=4
        )

        # Display overall churn benchmark
        ax.axhline(
            baseline_rate,
            color="#64748B",
            linestyle="--",
            linewidth=1.5,
            label="Overall churn rate"
        )

        ax.set_title(
            f"Churn Rate by {column}",
            fontweight="bold"
        )

        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel(column)
        ax.set_ylim(0, 100)

        ax.legend(loc="upper right")

    fig.suptitle(
        "Numerical Feature Bands and Customer Churn",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "numerical_band_churn_analysis.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":

    # Load only training features and target
    df = load_training_data()

    # Compare churn and non-churn customers
    statistics = numerical_churn_statistics(df)

    # Perform numerical band analysis
    band_summary = numerical_band_analysis(df)

    # Create output directory
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save aggregated statistics
    statistics.round(4).to_csv(
        METRICS_DIR / "numerical_churn_statistics.csv",
        index=False
    )

    band_summary.round(4).to_csv(
        METRICS_DIR / "numerical_band_churn_summary.csv",
        index=False
    )

    # Generate visualizations
    generate_churn_boxplots(df)

    generate_band_churn_plots(
        df,
        band_summary
    )

    print("\nGENERATED REPORTS")
    print("-" * 70)

    print("reports/metrics/numerical_churn_statistics.csv")
    print("reports/metrics/numerical_band_churn_summary.csv")
    print("reports/figures/numerical_churn_boxplots.png")
    print("reports/figures/numerical_band_churn_analysis.png")

    print("\nValidation and Test Data Accessed: NO")
    print("Original Dataset Modified: NO")
    print("EDA Status: SUCCESS")
    print("=" * 70)