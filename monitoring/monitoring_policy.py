import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

SEVERITY_RANK = {
    "NORMAL": 0,
    "WARNING": 1,
    "CRITICAL": 2
}

# Proposed operational monitoring thresholds
POLICY = {
    "success_rate": {
        "warning": 99.0,
        "critical": 95.0,
        "direction": "lower"
    },
    "p50_ms": {
        "warning": 50.0,
        "critical": 100.0,
        "direction": "higher"
    },
    "p95_ms": {
        "warning": 100.0,
        "critical": 200.0,
        "direction": "higher"
    },
    "p99_ms": {
        "warning": 200.0,
        "critical": 400.0,
        "direction": "higher"
    },
    "psi": {
        "warning": 0.10,
        "critical": 0.25,
        "direction": "higher"
    },
    "missing_rate_change": {
        "warning": 0.05,
        "critical": 0.10,
        "direction": "higher"
    },
    "unseen_category_rate": {
        "warning": 0.01,
        "critical": 0.05,
        "direction": "higher"
    },
    "flagged_rate_change": {
        "warning": 0.05,
        "critical": 0.10,
        "direction": "higher"
    },
    "precision": {
        "warning": 0.60,
        "critical": 0.50,
        "direction": "lower"
    },
    "recall": {
        "warning": 0.55,
        "critical": 0.45,
        "direction": "lower"
    }
}


# --------------------------------------------------
# 2. Load existing aggregate monitoring reports
# --------------------------------------------------

def load_json(filename):

    path = METRICS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required report missing: {filename}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# 3. Evaluate monitoring thresholds
# --------------------------------------------------

def evaluate_severity(value, policy_name):

    rule = POLICY[policy_name]

    if rule["direction"] == "higher":

        if value >= rule["critical"]:
            return "CRITICAL"

        if value >= rule["warning"]:
            return "WARNING"

    else:

        if value < rule["critical"]:
            return "CRITICAL"

        if value < rule["warning"]:
            return "WARNING"

    return "NORMAL"


# --------------------------------------------------
# 4. Create a standardized monitoring record
# --------------------------------------------------

def create_record(
    scenario,
    area,
    metric,
    value,
    severity,
    action,
    source
):

    return {
        "Scenario": scenario,
        "Monitoring_Area": area,
        "Metric": metric,
        "Value": value,
        "Severity": severity,
        "Recommended_Action": action,
        "Evidence_Source": source
    }


# --------------------------------------------------
# 5. Evaluate system and testing evidence
# --------------------------------------------------

def assess_system_evidence():

    tests = load_json(
        "automated_test_summary.json"
    )

    robustness = load_json(
        "robustness_summary.json"
    )

    benchmark = load_json(
        "inference_benchmark_summary.json"
    )

    records = []

    checks = [
        (
            "Automated test pass rate",
            tests["pass_rate_percent"],
            tests["overall_status"] == "PASS",
            "automated_test_summary.json"
        ),
        (
            "Robustness pass rate",
            robustness["pass_rate_percent"],
            robustness["overall_status"] == "PASS",
            "robustness_summary.json"
        ),
        (
            "Service healthy after robustness tests",
            robustness["service_healthy_after_tests"],
            robustness["service_healthy_after_tests"],
            "robustness_summary.json"
        ),
        (
            "Reference prediction reproducibility",
            robustness["reference_prediction_reproduced"],
            robustness["reference_prediction_reproduced"],
            "robustness_summary.json"
        )
    ]

    for metric, value, passed, source in checks:

        records.append(
            create_record(
                "Historical Test Evidence",
                "System Reliability",
                metric,
                value,
                "NORMAL" if passed else "CRITICAL",
                (
                    "Continue monitoring"
                    if passed
                    else "Investigate and block release"
                ),
                source
            )
        )

    # Benchmark success rate is calculated from
    # the confirmed successful and total requests.
    # Support nested report structures.

    def find_value(data, possible_keys):

        if not isinstance(data, dict):
            return None

        for key in possible_keys:

            if key in data:
                return data[key]

        for value in data.values():

            if isinstance(value, dict):

                found = find_value(
                    value,
                    possible_keys
                )

                if found is not None:
                    return found

        return None

    total = find_value(
        benchmark,
        ["total_requests", "benchmark_requests"]
    )

    successful = find_value(
        benchmark,
        ["successful_requests", "successful_predictions"]
    )

    if total is None or successful is None:

        raise ValueError(
            "Benchmark request counts not found. "
            "Check benchmark JSON structure."
        )

    if total <= 0 or not 0 <= successful <= total:

        raise ValueError(
            "Invalid benchmark request counts."
        )

    success_rate = successful / total * 100

    severity = evaluate_severity(
        success_rate,
        "success_rate"
    )

    records.append(
        create_record(
            "Historical Test Evidence",
            "System Performance",
            "Valid request success rate (%)",
            success_rate,
            severity,
            (
                "Continue monitoring"
                if severity == "NORMAL"
                else "Investigate request failures"
            ),
            "inference_benchmark_summary.json"
        )
    )

    # Read end-to-end HTTP latency statistics.
    # Identify the relevant nested dictionary.

    def find_http_latency(data):

        if not isinstance(data, dict):
            return None

        for key, value in data.items():

            normalized = key.lower()

            if (
                isinstance(value, dict)
                and (
                    "http" in normalized
                    or "end_to_end" in normalized
                    or "end-to-end" in normalized
                )
                and "p95_ms" in value
            ):
                return value

        for value in data.values():

            if isinstance(value, dict):

                found = find_http_latency(value)

                if found is not None:
                    return found

        return None

    latency = find_http_latency(benchmark)

    if latency is None:

        raise ValueError(
            "HTTP latency statistics not found. "
            "Check benchmark JSON structure."
        )

    for metric in ["p50_ms", "p95_ms", "p99_ms"]:

        value = float(latency[metric])

        severity = evaluate_severity(
            value,
            metric
        )

        records.append(
            create_record(
                "Historical Test Evidence",
                "System Performance",
                metric,
                value,
                severity,
                (
                    "Continue monitoring"
                    if severity == "NORMAL"
                    else "Investigate inference latency"
                ),
                "inference_benchmark_summary.json"
            )
        )

    return records


# --------------------------------------------------
# 6. Evaluate data quality and population drift
# --------------------------------------------------

def assess_population_drift():

    drift = pd.read_csv(
        METRICS_DIR / "drift_feature_results.csv"
    )

    predictions = pd.read_csv(
        METRICS_DIR / "drift_prediction_summary.csv"
    )

    records = []

    for scenario, group in drift.groupby(
        "Scenario",
        sort=False
    ):

        for _, row in group.iterrows():

            feature = row["Feature"]

            psi = float(row["PSI"])

            severity = evaluate_severity(
                psi,
                "psi"
            )

            area = (
                "Model Output Drift"
                if feature == "Churn_Score"
                else "Input Feature Drift"
            )

            records.append(
                create_record(
                    scenario,
                    area,
                    f"{feature} PSI",
                    psi,
                    severity,
                    (
                        "Continue monitoring"
                        if severity == "NORMAL"
                        else "Investigate distribution shift"
                    ),
                    "drift_feature_results.csv"
                )
            )

            # Exclude model output from input quality checks
            if feature == "Churn_Score":
                continue

            missing_change = float(
                row["Missing_Rate_Change"]
            )

            severity = evaluate_severity(
                missing_change,
                "missing_rate_change"
            )

            records.append(
                create_record(
                    scenario,
                    "Data Quality",
                    f"{feature} missing rate change",
                    missing_change,
                    severity,
                    (
                        "Continue monitoring"
                        if severity == "NORMAL"
                        else "Investigate missing data"
                    ),
                    "drift_feature_results.csv"
                )
            )

            # Unseen categories apply only to
            # categorical features.
            if pd.notna(
                row["Unseen_Category_Rate"]
            ):

                unseen_rate = float(
                    row["Unseen_Category_Rate"]
                )

                severity = evaluate_severity(
                    unseen_rate,
                    "unseen_category_rate"
                )

                records.append(
                    create_record(
                        scenario,
                        "Data Quality",
                        f"{feature} unseen category rate",
                        unseen_rate,
                        severity,
                        (
                            "Continue monitoring"
                            if severity == "NORMAL"
                            else "Review unfamiliar categories"
                        ),
                        "drift_feature_results.csv"
                    )
                )

        # Monitor retention workload relative
        # to the stable reference population.

        reference_rate = float(
            predictions.loc[
                predictions["Population"] == "Reference",
                "Flagged_Rate"
            ].iloc[0]
        )

        current_rate = float(
            predictions.loc[
                predictions["Population"] == scenario,
                "Flagged_Rate"
            ].iloc[0]
        )

        rate_change = abs(
            current_rate - reference_rate
        )

        severity = evaluate_severity(
            rate_change,
            "flagged_rate_change"
        )

        records.append(
            create_record(
                scenario,
                "Business Monitoring",
                "Absolute flagged rate change",
                rate_change,
                severity,
                (
                    "Continue monitoring"
                    if severity == "NORMAL"
                    else "Review retention campaign capacity"
                ),
                "drift_prediction_summary.csv"
            )
        )

    return records


# --------------------------------------------------
# 7. Determine recommended operational decisions
# --------------------------------------------------

def determine_decision(severity, scenario):

    if scenario == "Historical Test Evidence":

        if severity == "CRITICAL":
            return "BLOCK_RELEASE_PENDING_REVIEW"

        if severity == "WARNING":
            return "INVESTIGATE_TEST_RESULTS"

        return "TEST_EVIDENCE_ACCEPTABLE"

    if severity == "CRITICAL":
        return "PAUSE_AUTOMATED_RETENTION_PENDING_REVIEW"

    if severity == "WARNING":
        return "CONTINUE_WITH_ENHANCED_MONITORING"

    return "CONTINUE_NORMAL_OPERATION"


# --------------------------------------------------
# 8. Build scenario-level monitoring summary
# --------------------------------------------------

def build_summary(results):

    summaries = []

    for scenario, group in results.groupby(
        "Scenario",
        sort=False
    ):

        severity = max(
            group["Severity"],
            key=lambda value: SEVERITY_RANK[value]
        )

        summaries.append({
            "scenario": scenario,
            "total_checks": len(group),
            "normal_checks": int(
                (group["Severity"] == "NORMAL").sum()
            ),
            "warning_checks": int(
                (group["Severity"] == "WARNING").sum()
            ),
            "critical_checks": int(
                (group["Severity"] == "CRITICAL").sum()
            ),
            "overall_severity": severity,
            "recommended_decision": determine_decision(
                severity,
                scenario
            )
        })

    return summaries


# --------------------------------------------------
# 9. Save privacy-safe aggregate monitoring reports
# --------------------------------------------------

def save_reports(results, summaries):

    alerts = results[
        results["Severity"] != "NORMAL"
    ].copy()

    results.to_csv(
        METRICS_DIR / "monitoring_check_results.csv",
        index=False
    )

    alerts.to_csv(
        METRICS_DIR / "monitoring_alerts.csv",
        index=False
    )

    report = {
        "model_version": "1.0.0",
        "monitoring_mode": "Offline policy evaluation",
        "threshold_policy": POLICY,
        "scenario_summary": summaries,
        "total_alerts": len(alerts),
        "live_monitoring_enabled": False,
        "automatic_fallback_enabled": False,
        "production_model_performance": {
            "status": "PENDING_OBSERVED_LABELS",
            "metrics": [
                "Precision",
                "Recall",
                "Average Precision",
                "Macro F1"
            ]
        },
        "limitations": [
            "System metrics are historical benchmark evidence.",
            "Population drift is artificially simulated.",
            "Operational decisions are recommendations only.",
            "No automatic model retraining is performed.",
            "No individual customer records are exported."
        ]
    }

    with open(
        METRICS_DIR / "monitoring_decision_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )


# --------------------------------------------------
# 10. Display consolidated monitoring decisions
# --------------------------------------------------

def display_results(results, summaries):

    print("\n" + "=" * 90)

    print("CUSTOMER CHURN - MONITORING DECISION ENGINE")

    print("=" * 90)

    for summary in summaries:

        print(f"\nScenario: {summary['scenario']}")

        print("-" * 90)

        for key, value in summary.items():

            if key != "scenario":
                print(f"{key}: {value}")

    alerts = results[
        results["Severity"] != "NORMAL"
    ].copy()

    alerts["Severity_Rank"] = (
        alerts["Severity"].map(SEVERITY_RANK)
    )

    alerts = alerts.sort_values(
        ["Severity_Rank", "Metric"],
        ascending=[False, True]
    )

    print("\nACTIVE SIMULATED ALERTS")

    print("-" * 90)

    columns = [
        "Scenario",
        "Metric",
        "Value",
        "Severity",
        "Recommended_Action"
    ]

    print(
        alerts[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nProduction model performance:")

    print("PENDING_OBSERVED_LABELS")

    print("\nLive monitoring: NOT ENABLED")

    print("Automatic fallback: NOT ENABLED")

    print("\nReports saved successfully.")

    print("=" * 90)


# --------------------------------------------------
# 11. Main execution
# --------------------------------------------------

def main():

    records = []

    records.extend(
        assess_system_evidence()
    )

    records.extend(
        assess_population_drift()
    )

    results = pd.DataFrame(records)

    summaries = build_summary(results)

    save_reports(results, summaries)

    display_results(results, summaries)


if __name__ == "__main__":

    main()