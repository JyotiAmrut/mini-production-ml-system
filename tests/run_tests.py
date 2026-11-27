import json
import time
import pytest

from pathlib import Path
from collections import defaultdict


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

REPORT_PATH = METRICS_DIR / "automated_test_summary.json"


# --------------------------------------------------
# 2. Custom Pytest result collector
# --------------------------------------------------

class TestResultCollector:

    def __init__(self):

        self.results = defaultdict(
            lambda: {
                "passed": 0,
                "failed": 0,
                "skipped": 0,
                "errors": 0,
                "duration_seconds": 0.0
            }
        )

        self.warning_count = 0

    def pytest_runtest_logreport(self, report):

        # Extract filename only; avoid local paths
        test_file = Path(
            report.nodeid.split("::")[0]
        ).name

        result = self.results[test_file]

        # Include setup, execution and teardown duration
        result["duration_seconds"] += report.duration

        # Record normal test outcomes
        if report.when == "call":

            result[report.outcome] += 1

        # Record setup or teardown failures separately
        elif report.failed:

            result["errors"] += 1

        elif report.skipped and report.when == "setup":

            result["skipped"] += 1

    def pytest_warning_recorded(
        self,
        warning_message,
        when,
        nodeid,
        location
    ):

        # Count warnings without saving sensitive paths
        self.warning_count += 1


# --------------------------------------------------
# 3. Execute automated test suites
# --------------------------------------------------

def run_tests():

    collector = TestResultCollector()

    start_time = time.perf_counter()

    exit_code = pytest.main(
        [
            "tests/test_schemas.py",
            "tests/test_inference.py",
            "-q"
        ],
        plugins=[collector]
    )

    execution_time = (
        time.perf_counter() - start_time
    )

    return collector, int(exit_code), execution_time


# --------------------------------------------------
# 4. Build consolidated testing report
# --------------------------------------------------

def build_report(
    collector,
    exit_code,
    execution_time
):

    suites = {}

    for name, result in collector.results.items():

        total = (
            result["passed"]
            + result["failed"]
            + result["skipped"]
        )

        suites[name] = {
            "total_tests": total,
            "passed": result["passed"],
            "failed": result["failed"],
            "skipped": result["skipped"],
            "errors": result["errors"],
            "duration_seconds": round(
                result["duration_seconds"], 4
            )
        }

    total_tests = sum(
        item["total_tests"]
        for item in suites.values()
    )

    total_passed = sum(
        item["passed"]
        for item in suites.values()
    )

    total_failed = sum(
        item["failed"]
        for item in suites.values()
    )

    total_skipped = sum(
        item["skipped"]
        for item in suites.values()
    )

    total_errors = sum(
        item["errors"]
        for item in suites.values()
    )

    pass_rate = (
        total_passed / total_tests * 100
        if total_tests > 0
        else 0
    )

    # Verify all expected tests executed successfully
    all_tests_passed = (
        exit_code == 0
        and total_tests == 78
        and total_passed == 78
        and total_failed == 0
        and total_skipped == 0
        and total_errors == 0
    )

    report = {
        "model_version": "1.0.0",
        "testing_framework": "pytest",
        "test_data_type": "synthetic",
        "expected_tests": 78,
        "total_tests": total_tests,
        "passed": total_passed,
        "failed": total_failed,
        "skipped": total_skipped,
        "errors": total_errors,
        "warnings": collector.warning_count,
        "pass_rate_percent": round(pass_rate, 4),
        "execution_time_seconds": round(
            execution_time, 4
        ),
        "pytest_exit_code": exit_code,
        "test_suites": suites,
        "overall_status": (
            "PASS"
            if all_tests_passed
            else "FAIL"
        )
    }

    return report


# --------------------------------------------------
# 5. Save privacy-safe aggregate results
# --------------------------------------------------

def save_report(report):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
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
# 6. Display consolidated results
# --------------------------------------------------

def display_report(report):

    print("\n" + "=" * 70)

    print("CUSTOMER CHURN - AUTOMATED TEST SUMMARY")

    print("=" * 70)

    for name, result in report["test_suites"].items():

        print(f"\nTest Suite: {name}")

        print("-" * 70)

        print(f"Total Tests: {result['total_tests']}")

        print(f"Passed: {result['passed']}")

        print(f"Failed: {result['failed']}")

        print(f"Skipped: {result['skipped']}")

        print(f"Errors: {result['errors']}")

        print(
            f"Duration: "
            f"{result['duration_seconds']:.4f} seconds"
        )

    print("\n" + "=" * 70)

    print("CONSOLIDATED RESULTS")

    print("=" * 70)

    print(f"Expected Tests: {report['expected_tests']}")

    print(f"Total Tests: {report['total_tests']}")

    print(f"Passed: {report['passed']}")

    print(f"Failed: {report['failed']}")

    print(f"Skipped: {report['skipped']}")

    print(f"Errors: {report['errors']}")

    print(f"Warnings: {report['warnings']}")

    print(
        f"Pass Rate: "
        f"{report['pass_rate_percent']:.2f}%"
    )

    print(
        f"Execution Time: "
        f"{report['execution_time_seconds']:.4f} seconds"
    )

    print(f"Overall Status: {report['overall_status']}")

    print(
        f"\nReport Saved: "
        f"{REPORT_PATH.relative_to(PROJECT_ROOT)}"
    )

    print("=" * 70)


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    collector, exit_code, execution_time = run_tests()

    report = build_report(
        collector,
        exit_code,
        execution_time
    )

    save_report(report)

    display_report(report)

    # Return a non-zero exit code if verification fails
    raise SystemExit(
        0 if report["overall_status"] == "PASS" else 1
    )