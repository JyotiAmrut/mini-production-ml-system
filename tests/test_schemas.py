import pytest

from pydantic import ValidationError
from serving.schemas import PredictionRequest


# --------------------------------------------------
# 1. Synthetic customer profile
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
# 2. Valid input tests
# --------------------------------------------------

def test_valid_customer(valid_customer):

    request = PredictionRequest(**valid_customer)

    assert request.tenure == 5

    assert request.MonthlyCharges == 85.50

    assert len(request.model_dump()) == 19


def test_optional_null_values(valid_customer):

    valid_customer.update({
        "MonthlyCharges": None,
        "TotalCharges": None,
        "TechSupport": None
    })

    request = PredictionRequest(**valid_customer)

    assert request.MonthlyCharges is None

    assert request.TotalCharges is None

    assert request.TechSupport is None


def test_missing_optional_field(valid_customer):

    del valid_customer["TechSupport"]

    request = PredictionRequest(**valid_customer)

    assert request.TechSupport is None


def test_unseen_category(valid_customer):

    valid_customer["PaymentMethod"] = "Digital wallet"

    request = PredictionRequest(**valid_customer)

    assert request.PaymentMethod == "Digital wallet"


# --------------------------------------------------
# 3. Invalid numerical and categorical inputs
# --------------------------------------------------

@pytest.mark.parametrize(
    "field,value",
    [
        ("tenure", -5),
        ("tenure", 121),
        ("tenure", "5"),
        ("tenure", 5.5),
        ("tenure", True),
        ("SeniorCitizen", 2),
        ("SeniorCitizen", -1),
        ("MonthlyCharges", -10),
        ("MonthlyCharges", 999999),
        ("MonthlyCharges", "85.50"),
        ("MonthlyCharges", float("inf")),
        ("MonthlyCharges", float("nan")),
        ("TotalCharges", -100),
        ("TotalCharges", 60001),
        ("Contract", ""),
        ("Contract", "   "),
        ("PaymentMethod", 123),
        ("PaymentMethod", "X" * 101)
    ]
)
def test_invalid_field_values(
    valid_customer,
    field,
    value
):

    valid_customer[field] = value

    with pytest.raises(ValidationError):

        PredictionRequest(**valid_customer)


# --------------------------------------------------
# 4. Required feature validation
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
def test_missing_required_field(
    valid_customer,
    field
):

    del valid_customer[field]

    with pytest.raises(ValidationError):

        PredictionRequest(**valid_customer)


# --------------------------------------------------
# 5. Unexpected feature validation
# --------------------------------------------------

def test_unexpected_field(valid_customer):

    valid_customer["customerID"] = "SYNTHETIC001"

    with pytest.raises(ValidationError):

        PredictionRequest(**valid_customer)


# --------------------------------------------------
# 6. Cross-field business rule validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "changes",
    [
        {
            "PhoneService": "No",
            "MultipleLines": "Yes"
        },
        {
            "PhoneService": "Yes",
            "MultipleLines": "No phone service"
        },
        {
            "InternetService": "No",
            "OnlineSecurity": "Yes"
        },
        {
            "InternetService": "DSL",
            "TechSupport": "No internet service"
        }
    ]
)
def test_inconsistent_business_rules(
    valid_customer,
    changes
):

    valid_customer.update(changes)

    with pytest.raises(ValidationError):

        PredictionRequest(**valid_customer)


# --------------------------------------------------
# 7. Numerical boundary validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "field,value",
    [
        ("tenure", 0),
        ("tenure", 120),
        ("SeniorCitizen", 0),
        ("SeniorCitizen", 1),
        ("MonthlyCharges", 0),
        ("MonthlyCharges", 500),
        ("TotalCharges", 0),
        ("TotalCharges", 60000)
    ]
)
def test_valid_boundary_values(
    valid_customer,
    field,
    value
):

    valid_customer[field] = value

    request = PredictionRequest(**valid_customer)

    assert getattr(request, field) == value