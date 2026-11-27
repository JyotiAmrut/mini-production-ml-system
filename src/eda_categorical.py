import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from data_pipeline import PROJECT_ROOT


# Define input and output directories
DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


# Define categorical input features
CATEGORICAL_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]


def load_training_data():

    # Load training features and target only
    X = pd.read_csv(DATA_DIR / "X_train.csv")
    y = pd.read_csv(DATA_DIR / "y_train.csv")

    # Validate feature-target alignment
    if len(X) != len(y):

        raise ValueError(
            "Training feature and target count mismatch."
        )

    if not y["Churn"].isin([0, 1]).all():

        raise ValueError("Invalid target values.")

    # Combine features and target for EDA
    df = X.copy()
    df["Churn"] = y["Churn"].to_numpy()

    return df


def categorical_analysis(df):

    print("=" * 70)
    print("CUSTOMER CHURN - CATEGORICAL EDA")
    print("=" * 70)

    # Calculate training baseline
    total_customers = len(df)
    total_churn = int(df["Churn"].sum())
    baseline_rate = df["Churn"].mean()

    print(f"Training Records     : {total_customers:,}")
    print(f"Churn Customers      : {total_churn:,}")
    print(f"Baseline Churn Rate  : {baseline_rate:.2%}")
    print(f"Categorical Features : {len(CATEGORICAL_COLUMNS)}")

    all_results = []
    feature_results = []

    # Calculate category-level churn metrics
    for column in CATEGORICAL_COLUMNS:

        summary = (
            df.groupby(column, dropna=False)["Churn"]
            .agg(
                Customer_Count="size",
                Churn_Count="sum"
            )
            .reset_index()
            .rename(columns={column: "Category"})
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

        # Sort categories by churn rate
        summary = summary.sort_values(
            "Churn_Rate_Pct",
            ascending=False
        )

        all_results.append(summary)

        # Calculate churn rate variation within feature
        highest_rate = summary["Churn_Rate_Pct"].max()
        lowest_rate = summary["Churn_Rate_Pct"].min()

        feature_results.append({

            "Feature": column,

            "Category_Count": len(summary),

            "Highest_Churn_Rate": highest_rate,

            "Lowest_Churn_Rate": lowest_rate,

            "Churn_Rate_Gap_PP": (
                highest_rate - lowest_rate
            ),

            "Highest_Risk_Category": (
                summary.iloc[0]["Category"]
            )
        })

        print(f"\nFEATURE: {column}")
        print("-" * 70)

        print(
            summary[[
                "Category",
                "Customer_Count",
                "Non_Churn_Count",
                "Churn_Count",
                "Churn_Rate_Pct",
                "Churn_Lift"
            ]]
            .round(2)
            .to_string(index=False)
        )

    # Consolidate all categorical summaries
    category_summary = pd.concat(
        all_results,
        ignore_index=True
    )

    # Rank features by churn rate gap
    feature_summary = (
        pd.DataFrame(feature_results)
        .sort_values(
            "Churn_Rate_Gap_PP",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print("\nFEATURE-WISE CHURN RATE VARIATION")
    print("-" * 70)

    print(
        feature_summary
        .round(2)
        .to_string(index=False)
    )

    # Save aggregated analysis results
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    category_summary.round(4).to_csv(
        METRICS_DIR / "categorical_churn_summary.csv",
        index=False
    )

    feature_summary.round(4).to_csv(
        METRICS_DIR / "categorical_feature_summary.csv",
        index=False
    )

    return category_summary, feature_summary


def generate_categorical_plots(df, category_summary):

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sns.set_theme(style="whitegrid")

    baseline_rate = df["Churn"].mean() * 100

    # Select business-relevant categorical features
    selected_features = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "SeniorCitizen"
    ]

    fig, axes = plt.subplots(
        3, 2,
        figsize=(14, 14)
    )

    for ax, column in zip(
        axes.flatten(),
        selected_features
    ):

        # Extract category-level results
        plot_data = category_summary[
            category_summary["Feature"] == column
        ].copy()

        plot_data["Category"] = (
            plot_data["Category"].astype(str)
        )

        # Sort by churn rate
        plot_data = plot_data.sort_values(
            "Churn_Rate_Pct",
            ascending=False
        )

        # Highlight above-baseline categories
        colors = [
            "#D97706" if rate > baseline_rate
            else "#287E94"
            for rate in plot_data["Churn_Rate_Pct"]
        ]

        bars = ax.barh(
            plot_data["Category"],
            plot_data["Churn_Rate_Pct"],
            color=colors
        )

        # Display churn rate labels
        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=4
        )

        # Add overall training churn benchmark
        ax.axvline(
            baseline_rate,
            color="#64748B",
            linestyle="--",
            linewidth=1.5,
            label="Overall churn rate"
        )

        ax.set_title(
            column,
            fontweight="bold"
        )

        ax.set_xlabel("Churn Rate (%)")
        ax.set_ylabel("")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.legend(loc="lower right")

    fig.suptitle(
        "Categorical Features and Customer Churn - Training Data",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        FIGURE_DIR / "categorical_churn_analysis.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nGENERATED REPORTS")
    print("-" * 70)

    print("reports/metrics/categorical_churn_summary.csv")
    print("reports/metrics/categorical_feature_summary.csv")
    print("reports/figures/categorical_churn_analysis.png")


if __name__ == "__main__":

    # Load training data only
    df = load_training_data()

    # Perform categorical churn analysis
    category_summary, feature_summary = (
        categorical_analysis(df)
    )

    # Generate visualizations
    generate_categorical_plots(
        df,
        category_summary
    )

    print("\nValidation and Test Data Accessed: NO")
    print("Original Dataset Modified: NO")
    print("EDA Status: SUCCESS")
    print("=" * 70)