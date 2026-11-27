import json
import time
import hashlib
import logging
import platform

from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
import sklearn

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from serving.schemas import (
    PredictionRequest,
    PredictionResponse
)

from fastapi.exceptions import RequestValidationError


# --------------------------------------------------
# 1. Project and artifact configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "churn_pipeline.joblib"

METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


# Configure application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("churn_api")


# Store model and metadata in application memory
MODEL_STATE = {
    "model": None,
    "metadata": None,
    "ready": False,
    "loading_time_ms": None
}


# --------------------------------------------------
# 4. Calculate artifact checksum
# --------------------------------------------------

def calculate_checksum(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 5. Load and verify model artifacts
# --------------------------------------------------

def load_model_artifacts():

    start_time = time.perf_counter()

    # Verify required files exist
    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            "Model artifact unavailable."
        )

    if not METADATA_PATH.is_file():

        raise FileNotFoundError(
            "Model metadata unavailable."
        )

    # Load metadata
    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    # Verify artifact integrity
    expected_checksum = metadata[
        "artifact"
    ]["sha256"]

    actual_checksum = calculate_checksum(
        MODEL_PATH
    )

    if actual_checksum != expected_checksum:

        raise ValueError(
            "Artifact checksum mismatch."
        )

    # Verify runtime compatibility
    current_versions = {

        "python": platform.python_version(),

        "scikit_learn": sklearn.__version__,

        "numpy": np.__version__,

        "pandas": pd.__version__,

        "joblib": joblib.__version__

    }

    for dependency, current_version in (
        current_versions.items()
    ):

        expected_version = metadata[
            "runtime_versions"
        ][dependency]

        if current_version != expected_version:

            raise RuntimeError(
                f"Runtime version mismatch: "
                f"{dependency}"
            )

    # Load locally generated trusted model
    model = joblib.load(MODEL_PATH)

    # Verify class ordering
    if not np.array_equal(
        model.classes_,
        np.array([0, 1])
    ):

        raise ValueError(
            "Unexpected target class ordering."
        )

    # Verify input feature names
    expected_features = metadata[
        "input_schema"
    ]["feature_names"]

    if set(model.feature_names_in_) != set(
        expected_features
    ):

        raise ValueError(
            "Model input schema mismatch."
        )

    # Verify API request schema matches model schema
    if set(PredictionRequest.model_fields) != set(
        expected_features
    ):

        raise ValueError(
            "API request schema mismatch."
        )

    # Verify transformed feature names
    transformed_features = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
        .tolist()
    )

    if transformed_features != metadata[
        "transformed_schema"
    ]["feature_names"]:

        raise ValueError(
            "Transformed feature schema mismatch."
        )

    # Verify frozen decision threshold
    threshold = metadata["decision_threshold"]

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid decision threshold."
        )

    loading_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    return model, metadata, loading_time_ms


# --------------------------------------------------
# 6. Application startup and shutdown
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting churn inference service.")

    try:

        model, metadata, loading_time_ms = (
            load_model_artifacts()
        )

        MODEL_STATE.update({

            "model": model,

            "metadata": metadata,

            "ready": True,

            "loading_time_ms": loading_time_ms

        })

        logger.info(
            "Model version: %s",
            metadata["model_version"]
        )

        logger.info(
            "Artifact verification: PASS"
        )

        logger.info(
            "Model initialization time: %.4f ms",
            loading_time_ms
        )

        logger.info(
            "Inference service ready."
        )

    except Exception as error:

        MODEL_STATE.update({

            "model": None,

            "metadata": None,

            "ready": False,

            "loading_time_ms": None

        })

        # Avoid logging request data or sensitive paths
        logger.error(
            "Model initialization failed: %s",
            type(error).__name__
        )

    yield

    # Release model references during shutdown
    MODEL_STATE.update({

        "model": None,

        "metadata": None,

        "ready": False,

        "loading_time_ms": None

    })

    logger.info("Inference service stopped.")


# --------------------------------------------------
# 7. Initialize FastAPI application
# --------------------------------------------------

app = FastAPI(

    title="Customer Churn Prediction API",

    description=(
        "Machine learning inference service "
        "for customer churn classification."
    ),

    version="1.0.0",

    lifespan=lifespan

)
# --------------------------------------------------
# Privacy-safe request validation error handler
# --------------------------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    errors = []
    for error in exc.errors():
        errors.append({
            "loc": list(error["loc"]),
            "msg": error["msg"],
            "type": error["type"]
        })
    logger.warning(
        "Request validation failed. Error count: %d", len(errors)
    )
    return JSONResponse(status_code=422, content={"detail": errors})


# --------------------------------------------------
# 8. Root endpoint
# --------------------------------------------------

@app.get("/")
def root():

    return {

        "service": "Customer Churn Prediction API",

        "api_version": "1.0.0",

        "documentation": "/docs",

        "health_endpoint": "/health",

        "prediction_endpoint": "/predict"

    }


# --------------------------------------------------
# 9. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    if not MODEL_STATE["ready"]:

        return JSONResponse(

            status_code=503,

            content={

                "status": "unavailable",

                "model_loaded": False,

                "ready": False

            }

        )

    metadata = MODEL_STATE["metadata"]

    return {

        "status": "healthy",

        "model_loaded": True,

        "ready": True,

        "model_name": metadata["model_name"],

        "model_version": metadata["model_version"],

        "input_features": metadata[
            "input_schema"
        ]["feature_count"],

        "transformed_features": metadata[
            "transformed_schema"
        ]["feature_count"],

        "decision_threshold": metadata[
            "decision_threshold"
        ],

        "artifact_integrity": "verified",

        "initialization_time_ms": round(
            MODEL_STATE["loading_time_ms"],
            4
        )

    }


# --------------------------------------------------
# 10. Prediction endpoint
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    if not MODEL_STATE["ready"]:

        raise HTTPException(

            status_code=503,

            detail="Prediction model unavailable."

        )

    start_time = time.perf_counter()

    model = MODEL_STATE["model"]

    metadata = MODEL_STATE["metadata"]

    try:

        # Normalize missing values before constructing the DataFrame.
        payload = {
            key: np.nan if value is None else value
            for key, value in request.model_dump().items()
        }
        input_data = pd.DataFrame([payload])

        # Preserve numerical types for the fitted preprocessing pipeline.
        numerical_features = [
            "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"
        ]
        for feature in numerical_features:
            input_data[feature] = pd.to_numeric(
                input_data[feature], errors="raise"
            )

        # Match original fitted input column order
        input_data = input_data[
            list(model.feature_names_in_)
        ]

        # Preprocessing and inference
        churn_score = float(

            model.predict_proba(
                input_data
            )[0, 1]

        )

        if not np.isfinite(churn_score):

            raise ValueError(
                "Non-finite prediction score."
            )

        if not 0 <= churn_score <= 1:

            raise ValueError(
                "Prediction score out of range."
            )

        # Apply frozen production threshold
        threshold = metadata[
            "decision_threshold"
        ]

        prediction = int(
            churn_score >= threshold
        )

        prediction_label = (

            "Churn"

            if prediction == 1

            else "Non-Churn"

        )

        inference_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return PredictionResponse(

            model_version=metadata[
                "model_version"
            ],

            churn_score=churn_score,

            prediction=prediction,

            prediction_label=prediction_label,

            decision_threshold=threshold,

            inference_time_ms=round(
                inference_time_ms,
                4
            )

        )

    except Exception as error:

        # Do not log customer input or prediction payloads
        logger.error(
            "Inference failed: %s",
            type(error).__name__
        )

        raise HTTPException(

            status_code=500,

            detail="Prediction processing failed."

        ) from None
