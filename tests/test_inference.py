import pytest
import numpy as np

from fastapi.testclient import TestClient

from serving.app import app, MODEL_STATE


# --------------------------------------------------
# 1. Initialize API test client
# --------------------------------------------------

@pytest.fixture(scope="module")
def client():

    # Context manager triggers application startup
    # and loads the serialized model artifacts
    with TestClient(app) as test_client:

        yield test_client


# --------------------------------------------------
# 2. Synthetic customer profile
# --------------------------------------------------

@pytest.fixture
def valid_customer():

    return {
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


# --------------------------------------------------
# 3. Reusable prediction response verification
# --------------------------------------------------

def verify_prediction_response(response):

    assert response.status_code == 200

    result = response.json()

    expected_fields = {
        "model_version",
        "churn_score",
        "prediction",
        "prediction_label",
        "decision_threshold",
        "inference_time_ms"
    }

    # Verify response structure
    assert set(result.keys()) == expected_fields

    # Verify model version
    assert result["model_version"] == "1.0.0"

    # Verify prediction score
    assert np.isfinite(result["churn_score"])

    assert 0 <= result["churn_score"] <= 1

    # Verify frozen decision threshold
    assert result["decision_threshold"] == pytest.approx(
        0.411424143936983,
        rel=0,
        abs=1e-12
    )

    # Verify classification
    assert result["prediction"] in (0, 1)

    expected_prediction = int(
        result["churn_score"] >=
        result["decision_threshold"]
    )

    assert result["prediction"] == expected_prediction

    # Verify prediction label
    expected_label = (
        "Churn"
        if expected_prediction == 1
        else "Non-Churn"
    )

    assert result["prediction_label"] == expected_label

    # Verify inference time
    assert np.isfinite(result["inference_time_ms"])

    assert result["inference_time_ms"] >= 0

    return result


# --------------------------------------------------
# 4. Service endpoint tests
# --------------------------------------------------

def test_root_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200

    result = response.json()

    assert result["service"] == (
        "Customer Churn Prediction API"
    )

    assert result["prediction_endpoint"] == "/predict"

    assert result["health_endpoint"] == "/health"


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"

    assert result["model_loaded"] is True

    assert result["ready"] is True

    assert result["model_version"] == "1.0.0"

    assert result["input_features"] == 19

    assert result["transformed_features"] == 46

    assert result["artifact_integrity"] == "verified"


def test_openapi_endpoint(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths

    assert "/predict" in paths

    assert "post" in paths["/predict"]


# --------------------------------------------------
# 5. Valid prediction tests
# --------------------------------------------------

def test_valid_prediction(client, valid_customer):

    response = client.post(
        "/predict",
        json=valid_customer
    )

    verify_prediction_response(response)


def test_prediction_reproducibility(
    client,
    valid_customer
):

    results = []

    # Send the same request five times
    for _ in range(5):

        response = client.post(
            "/predict",
            json=valid_customer
        )

        result = verify_prediction_response(response)

        results.append(result)

    reference = results[0]

    for result in results[1:]:

        assert result["churn_score"] == pytest.approx(
            reference["churn_score"],
            rel=0,
            abs=1e-12
        )

        assert result["prediction"] == (
            reference["prediction"]
        )

        assert result["prediction_label"] == (
            reference["prediction_label"]
        )


# --------------------------------------------------
# 6. Missing-value inference tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "changes",
    [
        {"MonthlyCharges": None},

        {"TotalCharges": None},

        {"TechSupport": None},

        {
            "MonthlyCharges": None,
            "TotalCharges": None,
            "TechSupport": None
        }
    ]
)
def test_null_value_prediction(
    client,
    valid_customer,
    changes
):

    valid_customer.update(changes)

    response = client.post(
        "/predict",
        json=valid_customer
    )

    verify_prediction_response(response)


def test_missing_optional_feature(
    client,
    valid_customer
):

    del valid_customer["TechSupport"]

    response = client.post(
        "/predict",
        json=valid_customer
    )

    verify_prediction_response(response)


# --------------------------------------------------
# 7. Unseen categorical value tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "changes",
    [
        {"PaymentMethod": "Digital wallet"},

        {"Contract": "Three year"},

        {"InternetService": "Satellite"}
    ]
)
def test_unseen_category_prediction(
    client,
    valid_customer,
    changes
):

    valid_customer.update(changes)

    response = client.post(
        "/predict",
        json=valid_customer
    )

    verify_prediction_response(response)


# --------------------------------------------------
# 8. Invalid request tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "changes",
    [
        {"tenure": -5},

        {"tenure": "5"},

        {"tenure": 121},

        {"SeniorCitizen": 2},

        {"MonthlyCharges": -100},

        {"MonthlyCharges": 999999},

        {"TotalCharges": 60001},

        {"Contract": ""},

        {"customerID": "SYNTHETIC001"},

        {
            "PhoneService": "No",
            "MultipleLines": "Yes"
        },

        {
            "InternetService": "No",
            "OnlineSecurity": "Yes"
        }
    ]
)
def test_invalid_prediction_request(
    client,
    valid_customer,
    changes
):

    valid_customer.update(changes)

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 422

    result = response.json()

    assert "detail" in result

    assert len(result["detail"]) > 0

    # Verify structured validation errors
    # without raw input or exception context
    for error in result["detail"]:

        assert set(error.keys()) == {
            "loc",
            "msg",
            "type"
        }

        assert "input" not in error

        assert "ctx" not in error


# --------------------------------------------------
# 9. Missing required feature tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "field",
    [
        "tenure",
        "SeniorCitizen",
        "PhoneService",
        "InternetService",
        "Contract"
    ]
)
def test_missing_required_feature(
    client,
    valid_customer,
    field
):

    del valid_customer[field]

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 422


# --------------------------------------------------
# 10. Malformed request tests
# --------------------------------------------------

def test_malformed_json(client):

    response = client.post(
        "/predict",
        content='{"tenure": 5,',
        headers={
            "Content-Type": "application/json"
        }
    )

    assert response.status_code == 422


def test_empty_json(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_empty_request_body(client):

    response = client.post("/predict")

    assert response.status_code == 422


def test_invalid_json_structure(client):

    response = client.post(
        "/predict",
        json=[1, 2, 3]
    )

    assert response.status_code == 422


# --------------------------------------------------
# 11. Privacy-safe validation response
# --------------------------------------------------

def test_validation_error_privacy(
    client,
    valid_customer
):

    synthetic_marker = "SYNTHETIC_PRIVATE_VALUE"

    valid_customer["tenure"] = synthetic_marker

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 422

    # Raw invalid field value must not be echoed
    assert synthetic_marker not in response.text


# --------------------------------------------------
# 12. Model unavailability tests
# --------------------------------------------------

def test_model_unavailable_health(
    client,
    monkeypatch
):

    # Temporarily simulate model unavailability
    monkeypatch.setitem(
        MODEL_STATE,
        "ready",
        False
    )

    response = client.get("/health")

    assert response.status_code == 503

    result = response.json()

    assert result["status"] == "unavailable"

    assert result["ready"] is False


def test_model_unavailable_prediction(
    client,
    valid_customer,
    monkeypatch
):

    monkeypatch.setitem(
        MODEL_STATE,
        "ready",
        False
    )

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Prediction model unavailable."
    )


# --------------------------------------------------
# 13. Internal inference failure test
# --------------------------------------------------

def test_internal_inference_failure(
    client,
    valid_customer,
    monkeypatch
):

    # Simulate an unexpected prediction failure
    def simulated_failure(*args, **kwargs):

        raise RuntimeError(
            "SYNTHETIC_INTERNAL_FAILURE"
        )

    monkeypatch.setattr(
        MODEL_STATE["model"],
        "predict_proba",
        simulated_failure
    )

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Prediction processing failed."
    )

    # Internal exception details must not be exposed
    assert "SYNTHETIC_INTERNAL_FAILURE" not in (
        response.text
    )


# --------------------------------------------------
# 14. Service recovery verification
# --------------------------------------------------

def test_service_after_invalid_request(
    client,
    valid_customer
):

    invalid_customer = valid_customer.copy()

    invalid_customer["tenure"] = -10

    invalid_response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert invalid_response.status_code == 422

    # Verify subsequent valid requests still succeed
    valid_response = client.post(
        "/predict",
        json=valid_customer
    )

    verify_prediction_response(valid_response)

    health_response = client.get("/health")

    assert health_response.status_code == 200

    assert health_response.json()["ready"] is True