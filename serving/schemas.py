from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator
)


# --------------------------------------------------
# 1. Reusable categorical field type
# --------------------------------------------------

Category = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=100
    )
]


# --------------------------------------------------
# 2. Advanced prediction request schema
# --------------------------------------------------

class PredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    # Demographic features
    gender: Category | None = None

    SeniorCitizen: int = Field(
        ge=0,
        le=1
    )

    Partner: Category | None = None

    Dependents: Category | None = None

    # Customer tenure
    tenure: int = Field(
        ge=0,
        le=120
    )

    # Telephone services
    PhoneService: Category

    MultipleLines: Category | None = None

    # Internet services
    InternetService: Category

    OnlineSecurity: Category | None = None

    OnlineBackup: Category | None = None

    DeviceProtection: Category | None = None

    TechSupport: Category | None = None

    StreamingTV: Category | None = None

    StreamingMovies: Category | None = None

    # Billing and contract features
    Contract: Category

    PaperlessBilling: Category | None = None

    PaymentMethod: Category | None = None

    # Numerical billing features
    MonthlyCharges: float | None = Field(
        default=None,
        ge=0,
        le=500
    )

    TotalCharges: float | None = Field(
        default=None,
        ge=0,
        le=60000
    )


    # --------------------------------------------------
    # 3. Cross-field business rule validation
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_business_rules(self):

        # Phone service consistency
        if self.PhoneService == "No":

            if self.MultipleLines not in (
                None,
                "No phone service"
            ):

                raise ValueError(
                    "MultipleLines is inconsistent "
                    "with PhoneService."
                )

        if self.PhoneService == "Yes":

            if self.MultipleLines == "No phone service":

                raise ValueError(
                    "MultipleLines is inconsistent "
                    "with active phone service."
                )

        # Internet-dependent services
        internet_features = [

            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies"

        ]

        for feature in internet_features:

            value = getattr(self, feature)

            # Customer without internet service
            if self.InternetService == "No":

                if value not in (
                    None,
                    "No internet service"
                ):

                    raise ValueError(
                        f"{feature} is inconsistent "
                        "with InternetService."
                    )

            # Customer with known active internet service
            if self.InternetService in (
                "DSL",
                "Fiber optic"
            ):

                if value == "No internet service":

                    raise ValueError(
                        f"{feature} is inconsistent "
                        "with active internet service."
                    )

        return self


# --------------------------------------------------
# 4. Prediction response schema
# --------------------------------------------------

class PredictionResponse(BaseModel):

    model_version: str

    churn_score: float = Field(
        ge=0,
        le=1
    )

    prediction: Literal[0, 1]

    prediction_label: Literal[
        "Churn",
        "Non-Churn"
    ]

    decision_threshold: float = Field(
        ge=0,
        le=1
    )

    inference_time_ms: float = Field(
        ge=0
    )