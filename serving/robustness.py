import json
import time

from pathlib import Path
from collections import Counter

import httpx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from serving.benchmark import create_customer_profiles


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

BASE_URL = "http://127.0.0.1:8000"

TIMEOUT_SECONDS = 10

# Proposed diagnostic threshold for score sensitivity
SCORE_CHANGE_THRESHOLD = 0.10


# --------------------------------------------------
# 2. Create synthetic robustness scenarios
# --------------------------------------------------

def create_scenarios():

    base_customer = create_customer_profiles()[0]

    scenarios = []

    def add_scenario(
        name,
        category,
        changes=None,
        remove=None,
        expected_status=200
    ):

        customer = base_customer.copy()

        if changes:

            customer.update(changes)

        if remove:

            for field in remove:

                customer.pop(field, None)

        scenarios.append({
            "scenario": name,
            "category": category,
            "payload": customer,
            "expected_status": expected_status
        })

    # Reference scenario
    add_scenario(
        "Reference customer",
        "Reference"
    )

    # Missing-value scenarios
    add_scenario(
        "Missing monthly charges",
        "Missing Values",
        {"MonthlyCharges": None}
    )

    add_scenario(
        "Missing total charges",
        "Missing Values",
        {"TotalCharges": None}
    )

    add_scenario(
        "Missing tech support",
        "Missing Values",
        {"TechSupport": None}
    )

    add_scenario(
        "Multiple missing values",
        "Missing Values",
        {
            "MonthlyCharges": None,
            "TotalCharges": None,
            "TechSupport": None
        }
    )

    add_scenario(
        "Optional field omitted",
        "Missing Values",
        remove=["PaymentMethod"]
    )

    # Retain only the five required features
    required_features = {
        "SeniorCitizen",
        "tenure",
        "PhoneService",
        "InternetService",
        "Contract"
    }

    add_scenario(
        "All optional features omitted",
        "Missing Values",
        remove=[
            field
            for field in base_customer
            if field not in required_features
        ]
    )

    # Unseen categorical values
    add_scenario(
        "Unseen payment method",
        "Unseen Categories",
        {"PaymentMethod": "Digital wallet"}
    )

    add_scenario(
        "Unseen contract type",
        "Unseen Categories",
        {"Contract": "Three year"}
    )

    add_scenario(
        "Unseen internet service",
        "Unseen Categories",
        {"InternetService": "Satellite"}
    )

    add_scenario(
        "Multiple unseen categories",
        "Unseen Categories",
        {
            "PaymentMethod": "Digital wallet",
            "Contract": "Three year",
            "InternetService": "Satellite"
        }
    )

    # Extreme values within API guardrails
    add_scenario(
        "Minimum tenure",
        "Extreme Valid Values",
        {
            "tenure": 0,
            "TotalCharges": 0
        }
    )

    add_scenario(
        "Maximum allowed tenure",
        "Extreme Valid Values",
        {"tenure": 120}
    )

    add_scenario(
        "Minimum monthly charges",
        "Extreme Valid Values",
        {"MonthlyCharges": 0}
    )

    add_scenario(
        "Maximum allowed monthly charges",
        "Extreme Valid Values",
        {"MonthlyCharges": 500}
    )

    add_scenario(
        "Minimum total charges",
        "Extreme Valid Values",
        {"TotalCharges": 0}
    )

    add_scenario(
        "Maximum allowed total charges",
        "Extreme Valid Values",
        {"TotalCharges": 60000}
    )

    # Invalid input scenarios
    add_scenario(
        "Negative tenure",
        "Invalid Inputs",
        {"tenure": -5},
        expected_status=422
    )

    add_scenario(
        "Tenure above allowed limit",
        "Invalid Inputs",
        {"tenure": 121},
        expected_status=422
    )

    add_scenario(
        "Incorrect numerical data type",
        "Invalid Inputs",
        {"tenure": "5"},
        expected_status=422
    )

    add_scenario(
        "Invalid senior citizen flag",
        "Invalid Inputs",
        {"SeniorCitizen": 2},
        expected_status=422
    )

    add_scenario(
        "Excessive monthly charges",
        "Invalid Inputs",
        {"MonthlyCharges": 999999},
        expected_status=422
    )

    add_scenario(
        "Missing required contract",
        "Invalid Inputs",
        remove=["Contract"],
        expected_status=422
    )

    add_scenario(
        "Unexpected customer identifier",
        "Invalid Inputs",
        {"customerID": "SYNTHETIC001"},
        expected_status=422
    )

    add_scenario(
        "Inconsistent phone service",
        "Invalid Inputs",
        {
            "PhoneService": "No",
            "MultipleLines": "Yes"
        },
        expected_status=422
    )

    # Malformed request scenarios
    scenarios.append({
        "scenario": "Malformed JSON",
        "category": "Malformed Requests",
        "raw_content": '{"tenure": 5,',
        "expected_status": 422
    })

    scenarios.append({
        "scenario": "Invalid JSON structure",
        "category": "Malformed Requests",
        "payload": [1, 2, 3],
        "expected_status": 422
    })

    return scenarios


# --------------------------------------------------
# 3. Execute an individual scenario
# --------------------------------------------------

def execute_scenario(
    client,
    scenario,
    reference_score=None,
    reference_prediction=None
):

    start_time = time.perf_counter()

    result = {
        "Scenario": scenario["scenario"],
        "Category": scenario["category"],
        "Expected_Status": scenario["expected_status"],
        "Actual_Status": None,
        "Churn_Score": None,
        "Prediction": None,
        "Score_Change": None,
        "Absolute_Score_Change": None,
        "Classification_Changed": None,
        "Sensitivity_Flag": None,
        "Latency_ms": None,
        "Result": "FAIL"
    }

    try:

        if "raw_content" in scenario:

            response = client.post(
                "/predict",
                content=scenario["raw_content"],
                headers={
                    "Content-Type": "application/json"
                }
            )

        else:

            response = client.post(
                "/predict",
                json=scenario["payload"]
            )

        result["Latency_ms"] = round(
            (time.perf_counter() - start_time) * 1000,
            4
        )

        result["Actual_Status"] = response.status_code

        # Verify expected HTTP status
        if (
            response.status_code
            != scenario["expected_status"]
        ):

            return result

        # Verify successful prediction responses
        if response.status_code == 200:

            body = response.json()

            score = float(body["churn_score"])

            threshold = float(
                body["decision_threshold"]
            )

            prediction = int(body["prediction"])

            if (
                not np.isfinite(score)
                or not 0 <= score <= 1
                or not np.isfinite(threshold)
                or not 0 <= threshold <= 1
                or prediction != int(score >= threshold)
            ):

                return result

            result["Churn_Score"] = score

            result["Prediction"] = prediction

            if reference_score is not None:

                score_change = score - reference_score

                result["Score_Change"] = score_change

                result["Absolute_Score_Change"] = abs(
                    score_change
                )

                result["Classification_Changed"] = (
                    prediction != reference_prediction
                )

                result["Sensitivity_Flag"] = (
                    abs(score_change)
                    >= SCORE_CHANGE_THRESHOLD
                )

        # Verify structured rejection responses
        elif response.status_code == 422:

            body = response.json()

            if not body.get("detail"):

                return result

            for error in body["detail"]:

                if (
                    "input" in error
                    or "ctx" in error
                ):

                    return result

        result["Result"] = "PASS"

    except Exception as error:

        # Store exception type only
        result["Actual_Status"] = type(error).__name__

    return result


# --------------------------------------------------
# 4. Execute all robustness scenarios
# --------------------------------------------------

def run_robustness_tests():

    scenarios = create_scenarios()

    results = []

    with httpx.Client(
        base_url=BASE_URL,
        timeout=TIMEOUT_SECONDS
    ) as client:

        health = client.get("/health")

        health.raise_for_status()

        if not health.json()["ready"]:

            raise RuntimeError(
                "Inference service is not ready."
            )

        # Establish reference prediction
        reference = execute_scenario(
            client,
            scenarios[0]
        )

        if reference["Result"] != "PASS":

            raise RuntimeError(
                "Reference prediction failed."
            )

        reference_score = reference["Churn_Score"]

        reference_prediction = reference["Prediction"]

        reference["Score_Change"] = 0.0

        reference["Absolute_Score_Change"] = 0.0

        reference["Classification_Changed"] = False

        reference["Sensitivity_Flag"] = False

        results.append(reference)

        # Execute perturbed and invalid inputs
        for scenario in scenarios[1:]:

            result = execute_scenario(
                client,
                scenario,
                reference_score,
                reference_prediction
            )

            results.append(result)

            print(
                f"{result['Scenario']}: "
                f"{result['Actual_Status']} | "
                f"{result['Result']}"
            )

        # Verify service availability after testing
        final_health = client.get("/health")

        service_healthy = (
            final_health.status_code == 200
            and final_health.json().get("ready") is True
        )

        # Repeat original prediction after invalid requests
        recovery = execute_scenario(
            client,
            scenarios[0],
            reference_score,
            reference_prediction
        )

        reference_reproduced = (
            recovery["Result"] == "PASS"
            and recovery["Prediction"]
            == reference_prediction
            and np.isclose(
                recovery["Churn_Score"],
                reference_score,
                rtol=0,
                atol=1e-12
            )
        )

    return (
        pd.DataFrame(results),
        bool(service_healthy),
        bool(reference_reproduced)
    )


# --------------------------------------------------
# 5. Generate robustness summary
# --------------------------------------------------

def build_summary(
    results,
    service_healthy,
    reference_reproduced
):

    total = len(results)

    passed = int(
        (results["Result"] == "PASS").sum()
    )

    valid = results[
        (results["Expected_Status"] == 200)
        & (results["Result"] == "PASS")
        & (results["Category"] != "Reference")
    ]

    invalid = results[
        results["Expected_Status"] == 422
    ]

    category_summary = []

    for category, group in results.groupby(
        "Category",
        sort=False
    ):

        category_summary.append({
            "category": category,
            "total": len(group),
            "passed": int(
                (group["Result"] == "PASS").sum()
            ),
            "failed": int(
                (group["Result"] == "FAIL").sum()
            )
        })

    reference = results.iloc[0]

    summary = {
        "model_version": "1.0.0",
        "test_data_type": "Synthetic",
        "total_scenarios": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate_percent": round(
            passed / total * 100,
            4
        ),
        "reference_churn_score": float(
            reference["Churn_Score"]
        ),
        "reference_prediction": int(
            reference["Prediction"]
        ),
        "successful_valid_perturbations": len(valid),
        "invalid_requests_tested": len(invalid),
        "invalid_requests_correctly_rejected": int(
            (invalid["Result"] == "PASS").sum()
        ),
        "mean_absolute_score_change": (
            float(valid["Absolute_Score_Change"].mean())
            if len(valid) else None
        ),
        "maximum_absolute_score_change": (
            float(valid["Absolute_Score_Change"].max())
            if len(valid) else None
        ),
        "classification_changes": int(
            valid["Classification_Changed"].eq(True).sum()
        ),
        "score_sensitivity_threshold": (
            SCORE_CHANGE_THRESHOLD
        ),
        "sensitivity_flags": int(
            valid["Sensitivity_Flag"].eq(True).sum()
        ),
        "http_status_counts": dict(
            Counter(
                results["Actual_Status"].astype(str)
            )
        ),
        "service_healthy_after_tests": service_healthy,
        "reference_prediction_reproduced": (
            reference_reproduced
        ),
        "category_summary": category_summary,
        "overall_status": (
            "PASS"
            if (
                passed == total
                and service_healthy
                and reference_reproduced
            )
            else "FAIL"
        )
    }

    return summary


# --------------------------------------------------
# 6. Save reports
# --------------------------------------------------

def save_reports(results, summary):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Scenario-level synthetic test results only
    results.to_csv(
        METRICS_DIR / "robustness_test_results.csv",
        index=False
    )

    with open(
        METRICS_DIR / "robustness_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    pd.DataFrame(
        summary["category_summary"]
    ).to_csv(
        METRICS_DIR / "robustness_category_summary.csv",
        index=False
    )


# --------------------------------------------------
# 7. Visualize prediction sensitivity
# --------------------------------------------------

def create_visualizations(results):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    valid = results[
        (results["Expected_Status"] == 200)
        & (results["Result"] == "PASS")
        & (results["Category"] != "Reference")
    ].copy()

    valid = valid.sort_values("Score_Change")

    if valid.empty:

        return

    colors = [
        "#D62728" if value >= 0 else "#2878B5"
        for value in valid["Score_Change"]
    ]

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.barh(
        valid["Scenario"],
        valid["Score_Change"],
        color=colors
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.axvline(
        SCORE_CHANGE_THRESHOLD,
        color="gray",
        linestyle="--"
    )

    ax.axvline(
        -SCORE_CHANGE_THRESHOLD,
        color="gray",
        linestyle="--",
        label="Sensitivity threshold (+/- 0.10)"
    )

    ax.set_title(
        "Churn Score Sensitivity to Input Perturbations"
    )

    ax.set_xlabel(
        "Change in Churn Score from Reference"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "robustness_score_sensitivity.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 8. Display consolidated results
# --------------------------------------------------

def display_results(results, summary):

    print("\n" + "=" * 75)

    print("ROBUSTNESS TEST RESULTS")

    print("=" * 75)

    display_columns = [
        "Scenario",
        "Expected_Status",
        "Actual_Status",
        "Churn_Score",
        "Score_Change",
        "Result"
    ]

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nCATEGORY SUMMARY")

    print("-" * 75)

    print(
        pd.DataFrame(
            summary["category_summary"]
        ).to_string(index=False)
    )

    print("\nCONSOLIDATED ROBUSTNESS SUMMARY")

    print("-" * 75)

    for key, value in summary.items():

        if key != "category_summary":

            print(f"{key}: {value}")

    print("\nReports and figure saved successfully.")

    print("=" * 75)


# --------------------------------------------------
# 9. Main execution
# --------------------------------------------------

def main():

    results, healthy, reproduced = (
        run_robustness_tests()
    )

    summary = build_summary(
        results,
        healthy,
        reproduced
    )

    save_reports(results, summary)

    create_visualizations(results)

    display_results(results, summary)

    raise SystemExit(
        0 if summary["overall_status"] == "PASS" else 1
    )


if __name__ == "__main__":

    main()