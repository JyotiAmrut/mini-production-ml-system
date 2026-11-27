import json
import time

from pathlib import Path
from collections import Counter

import httpx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Benchmark configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

BASE_URL = "http://127.0.0.1:8000"

WARMUP_REQUESTS = 50

BENCHMARK_REQUESTS = 1000

TIMEOUT_SECONDS = 10

PERFORMANCE_TARGETS = {
    "p50_ms": 50,
    "p95_ms": 100,
    "p99_ms": 200,
    "success_rate_percent": 99
}


# --------------------------------------------------
# 2. Create synthetic customer profiles
# --------------------------------------------------

def create_customer_profiles():

    base_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.50,
        "TotalCharges": 427.50
    }

    # Profile 1: Recently acquired customer
    profile_1 = base_customer.copy()

    # Profile 2: Long-tenure customer
    profile_2 = {
        **base_customer,
        "tenure": 60,
        "Contract": "Two year",
        "Partner": "Yes",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 95.00,
        "TotalCharges": 5700.00
    }

    # Profile 3: Customer without internet service
    profile_3 = {
        **base_customer,
        "tenure": 24,
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "MonthlyCharges": 20.00,
        "TotalCharges": 480.00,
        "Contract": "One year"
    }

    # Profile 4: Customer with optional missing values
    profile_4 = {
        **base_customer,
        "MonthlyCharges": None,
        "TotalCharges": None,
        "TechSupport": None
    }

    # Profile 5: Customer with an unseen category
    profile_5 = {
        **base_customer,
        "PaymentMethod": "Digital wallet"
    }

    return [
        profile_1,
        profile_2,
        profile_3,
        profile_4,
        profile_5
    ]


# --------------------------------------------------
# 3. Verify service availability
# --------------------------------------------------

def verify_service(client):

    response = client.get("/health")

    response.raise_for_status()

    health = response.json()

    if not health["ready"]:

        raise RuntimeError(
            "Inference service is not ready."
        )

    print("\nSERVICE HEALTH VERIFICATION")

    print("-" * 65)

    print(f"Status: {health['status']}")

    print(f"Model: {health['model_name']}")

    print(f"Version: {health['model_version']}")

    print(
        f"Artifact Integrity: "
        f"{health['artifact_integrity']}"
    )

    print(
        f"Initialization Time: "
        f"{health['initialization_time_ms']:.4f} ms"
    )

    return health


# --------------------------------------------------
# 4. Execute one prediction request
# --------------------------------------------------

def execute_request(client, customer):

    start_time = time.perf_counter()

    try:

        response = client.post(
            "/predict",
            json=customer
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        if response.status_code != 200:

            return {
                "success": False,
                "status": str(response.status_code),
                "end_to_end_ms": elapsed_ms,
                "internal_ms": None
            }

        result = response.json()

        score = float(result["churn_score"])

        threshold = float(
            result["decision_threshold"]
        )

        internal_ms = float(
            result["inference_time_ms"]
        )

        # Verify prediction response consistency
        if (
            not np.isfinite(score)
            or not 0 <= score <= 1
            or not np.isfinite(threshold)
            or not 0 <= threshold <= 1
            or result["prediction"] != int(
                score >= threshold
            )
            or not np.isfinite(internal_ms)
            or internal_ms < 0
        ):

            raise ValueError(
                "Invalid prediction response."
            )

        return {
            "success": True,
            "status": "200",
            "end_to_end_ms": elapsed_ms,
            "internal_ms": internal_ms
        }

    except Exception as error:

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "success": False,
            "status": type(error).__name__,
            "end_to_end_ms": elapsed_ms,
            "internal_ms": None
        }


# --------------------------------------------------
# 5. Warm up the inference service
# --------------------------------------------------

def warmup_service(client, profiles):

    print("\nWARM-UP PHASE")

    print("-" * 65)

    successful = 0

    for index in range(WARMUP_REQUESTS):

        customer = profiles[
            index % len(profiles)
        ]

        result = execute_request(
            client,
            customer
        )

        successful += int(result["success"])

    print(f"Warm-up Requests: {WARMUP_REQUESTS}")

    print(f"Successful Requests: {successful}")

    if successful != WARMUP_REQUESTS:

        raise RuntimeError(
            "Warm-up verification failed."
        )

    print("Warm-up Status: PASS")


# --------------------------------------------------
# 6. Execute measured benchmark requests
# --------------------------------------------------

def run_benchmark(client, profiles):

    print("\nBENCHMARK EXECUTION")

    print("-" * 65)

    results = []

    benchmark_start = time.perf_counter()

    for index in range(BENCHMARK_REQUESTS):

        customer = profiles[
            index % len(profiles)
        ]

        result = execute_request(
            client,
            customer
        )

        results.append(result)

        if (index + 1) % 100 == 0:

            print(
                f"Completed: {index + 1}/"
                f"{BENCHMARK_REQUESTS}"
            )

    total_duration = (
        time.perf_counter() - benchmark_start
    )

    return results, total_duration


# --------------------------------------------------
# 7. Calculate latency statistics
# --------------------------------------------------

def calculate_latency_statistics(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if len(values) == 0:

        raise ValueError(
            "No successful latency observations."
        )

    return {
        "minimum_ms": round(
            float(np.min(values)), 4
        ),
        "maximum_ms": round(
            float(np.max(values)), 4
        ),
        "mean_ms": round(
            float(np.mean(values)), 4
        ),
        "std_ms": round(
            float(np.std(values)), 4
        ),
        "p50_ms": round(
            float(np.percentile(values, 50)), 4
        ),
        "p90_ms": round(
            float(np.percentile(values, 90)), 4
        ),
        "p95_ms": round(
            float(np.percentile(values, 95)), 4
        ),
        "p99_ms": round(
            float(np.percentile(values, 99)), 4
        )
    }


# --------------------------------------------------
# 8. Build benchmark summary
# --------------------------------------------------

def build_summary(
    results,
    total_duration,
    health
):

    successful_results = [
        result
        for result in results
        if result["success"]
    ]

    total_requests = len(results)

    successful_requests = len(
        successful_results
    )

    failed_requests = (
        total_requests - successful_requests
    )

    success_rate = (
        successful_requests / total_requests
    ) * 100

    end_to_end_values = [
        result["end_to_end_ms"]
        for result in successful_results
    ]

    internal_values = [
        result["internal_ms"]
        for result in successful_results
    ]

    end_to_end_stats = (
        calculate_latency_statistics(
            end_to_end_values
        )
    )

    internal_stats = (
        calculate_latency_statistics(
            internal_values
        )
    )

    target_checks = {
        "p50": (
            end_to_end_stats["p50_ms"]
            < PERFORMANCE_TARGETS["p50_ms"]
        ),
        "p95": (
            end_to_end_stats["p95_ms"]
            < PERFORMANCE_TARGETS["p95_ms"]
        ),
        "p99": (
            end_to_end_stats["p99_ms"]
            < PERFORMANCE_TARGETS["p99_ms"]
        ),
        "success_rate": (
            success_rate >=
            PERFORMANCE_TARGETS[
                "success_rate_percent"
            ]
        )
    }

    summary = {
        "model_name": health["model_name"],
        "model_version": health["model_version"],
        "benchmark_environment": "Local HTTP CPU",
        "test_data_type": "Synthetic",
        "synthetic_profiles": 5,
        "concurrent_clients": 1,
        "warmup_requests": WARMUP_REQUESTS,
        "total_requests": total_requests,
        "successful_requests": successful_requests,
        "failed_requests": failed_requests,
        "success_rate_percent": round(
            success_rate, 4
        ),
        "total_duration_seconds": round(
            total_duration, 4
        ),
        "throughput_requests_per_second": round(
            total_requests / total_duration, 4
        ),
        "successful_predictions_per_second": round(
            successful_requests / total_duration, 4
        ),
        "model_initialization_ms": health[
            "initialization_time_ms"
        ],
        "end_to_end_latency": end_to_end_stats,
        "internal_inference_latency": internal_stats,
        "mean_overhead_ms": round(
            float(
                np.mean(end_to_end_values)
                - np.mean(internal_values)
            ),
            4
        ),
        "response_status_counts": dict(
            Counter(
                result["status"]
                for result in results
            )
        ),
        "performance_targets": PERFORMANCE_TARGETS,
        "target_checks": target_checks,
        "overall_performance_status": (
            "PASS"
            if all(target_checks.values())
            else "TARGET_NOT_MET"
        )
    }

    return summary


# --------------------------------------------------
# 9. Save aggregate benchmark reports
# --------------------------------------------------

def save_reports(summary):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = (
        METRICS_DIR /
        "inference_benchmark_summary.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    latency_table = pd.DataFrame([
        {
            "Latency_Type": "End-to-End HTTP",
            **summary["end_to_end_latency"]
        },
        {
            "Latency_Type": "Internal Inference",
            **summary["internal_inference_latency"]
        }
    ])

    csv_path = (
        METRICS_DIR /
        "inference_latency_statistics.csv"
    )

    latency_table.to_csv(
        csv_path,
        index=False
    )

    print("\nREPORTS SAVED")

    print("-" * 65)

    print(json_path.relative_to(PROJECT_ROOT))

    print(csv_path.relative_to(PROJECT_ROOT))


# --------------------------------------------------
# 10. Generate benchmark visualizations
# --------------------------------------------------

def create_visualizations(results, summary):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    successful_results = [
        result
        for result in results
        if result["success"]
    ]

    end_to_end = np.array([
        result["end_to_end_ms"]
        for result in successful_results
    ])

    internal = np.array([
        result["internal_ms"]
        for result in successful_results
    ])

    # Figure 1: End-to-end latency distribution
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.hist(
        end_to_end,
        bins=40,
        color="#2878B5",
        edgecolor="white",
        alpha=0.85
    )

    for percentile, color in [
        (50, "#2CA02C"),
        (95, "#FF9800"),
        (99, "#D62728")
    ]:

        value = np.percentile(
            end_to_end,
            percentile
        )

        ax.axvline(
            value,
            color=color,
            linestyle="--",
            linewidth=2,
            label=(
                f"p{percentile}: "
                f"{value:.2f} ms"
            )
        )

    ax.set_title(
        "End-to-End HTTP Inference Latency"
    )

    ax.set_xlabel("Latency (milliseconds)")

    ax.set_ylabel("Number of Requests")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        "inference_latency_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 2: Latency percentile comparison
    percentiles = ["p50", "p95", "p99"]

    end_to_end_percentiles = [
        summary["end_to_end_latency"][
            f"{item}_ms"
        ]
        for item in percentiles
    ]

    internal_percentiles = [
        summary["internal_inference_latency"][
            f"{item}_ms"
        ]
        for item in percentiles
    ]

    targets = [
        PERFORMANCE_TARGETS[f"{item}_ms"]
        for item in percentiles
    ]

    positions = np.arange(
        len(percentiles)
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars_1 = ax.bar(
        positions - width,
        end_to_end_percentiles,
        width,
        label="End-to-End HTTP",
        color="#2878B5"
    )

    bars_2 = ax.bar(
        positions,
        internal_percentiles,
        width,
        label="Internal Inference",
        color="#59A14F"
    )

    bars_3 = ax.bar(
        positions + width,
        targets,
        width,
        label="Proposed Target",
        color="#B0B0B0"
    )

    for bars in [
        bars_1,
        bars_2,
        bars_3
    ]:

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3
        )

    ax.set_xticks(
        positions,
        percentiles
    )

    ax.set_ylabel("Latency (milliseconds)")

    ax.set_title(
        "Inference Latency vs Performance Targets"
    )

    ax.legend()

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        "inference_latency_percentiles.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Figure 3: Empirical cumulative distribution
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for values, label, color in [
        (
            end_to_end,
            "End-to-End HTTP",
            "#2878B5"
        ),
        (
            internal,
            "Internal Inference",
            "#59A14F"
        )
    ]:

        sorted_values = np.sort(values)

        cumulative = (
            np.arange(
                1,
                len(sorted_values) + 1
            ) / len(sorted_values)
        )

        ax.step(
            sorted_values,
            cumulative * 100,
            where="post",
            label=label,
            color=color
        )

    ax.axhline(
        95,
        linestyle="--",
        color="gray",
        label="95th Percentile"
    )

    ax.set_title(
        "Cumulative Inference Latency Distribution"
    )

    ax.set_xlabel("Latency (milliseconds)")

    ax.set_ylabel("Completed Requests (%)")

    ax.set_ylim(0, 101)

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        "inference_latency_cdf.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nBENCHMARK FIGURES SAVED")

    print("-" * 65)

    print("inference_latency_distribution.png")

    print("inference_latency_percentiles.png")

    print("inference_latency_cdf.png")


# --------------------------------------------------
# 11. Display benchmark results
# --------------------------------------------------

def display_summary(summary):

    print("\n" + "=" * 65)

    print("INFERENCE BENCHMARK SUMMARY")

    print("=" * 65)

    print(
        f"Total Requests: "
        f"{summary['total_requests']}"
    )

    print(
        f"Successful Requests: "
        f"{summary['successful_requests']}"
    )

    print(
        f"Failed Requests: "
        f"{summary['failed_requests']}"
    )

    print(
        f"Success Rate: "
        f"{summary['success_rate_percent']:.2f}%"
    )

    print(
        f"Total Duration: "
        f"{summary['total_duration_seconds']:.4f}s"
    )

    print(
        f"Throughput: "
        f"{summary['throughput_requests_per_second']:.4f}"
        f" requests/second"
    )

    print(
        f"Successful Predictions/Second: "
        f"{summary['successful_predictions_per_second']:.4f}"
    )

    for name, key in [
        (
            "END-TO-END HTTP LATENCY",
            "end_to_end_latency"
        ),
        (
            "INTERNAL INFERENCE LATENCY",
            "internal_inference_latency"
        )
    ]:

        print("\n" + name)

        print("-" * 65)

        for metric, value in summary[key].items():

            print(f"{metric}: {value:.4f}")

    print(
        f"\nMean Overhead: "
        f"{summary['mean_overhead_ms']:.4f} ms"
    )

    print("\nPERFORMANCE TARGET VERIFICATION")

    print("-" * 65)

    for metric, passed in (
        summary["target_checks"].items()
    ):

        status = (
            "PASS"
            if passed
            else "TARGET_NOT_MET"
        )

        print(f"{metric}: {status}")

    print(
        f"\nOverall Performance Status: "
        f"{summary['overall_performance_status']}"
    )

    print("=" * 65)


# --------------------------------------------------
# 12. Main execution
# --------------------------------------------------

def main():

    profiles = create_customer_profiles()

    with httpx.Client(
        base_url=BASE_URL,
        timeout=TIMEOUT_SECONDS
    ) as client:

        health = verify_service(client)

        warmup_service(
            client,
            profiles
        )

        results, total_duration = (
            run_benchmark(
                client,
                profiles
            )
        )

    summary = build_summary(
        results,
        total_duration,
        health
    )

    save_reports(summary)

    create_visualizations(
        results,
        summary
    )

    display_summary(summary)


if __name__ == "__main__":

    main()