
import re
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from laptop_price_prediction.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MODEL_PATH,
    NUMERICAL_FEATURES,
)


UNKNOWN_CATEGORY = "__unknown_input__"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def find_encoder(estimator):
    if isinstance(estimator, OneHotEncoder):
        return estimator

    if isinstance(estimator, Pipeline):
        for _, step in estimator.steps:
            encoder = find_encoder(step)

            if encoder is not None:
                return encoder

    if isinstance(estimator, ColumnTransformer):
        for _, transformer, _ in estimator.transformers_:
            if isinstance(transformer, str):
                continue

            encoder = find_encoder(transformer)

            if encoder is not None:
                return encoder

    return None


def get_category_values(model):
    encoder = find_encoder(model)

    if encoder is None:
        raise RuntimeError(
            "OneHotEncoder not found in the trained model."
        )

    return {
        feature: [
            str(category)
            for category in categories
        ]
        for feature, categories in zip(
            CATEGORICAL_FEATURES,
            encoder.categories_,
        )
    }


def normalize_category(
    feature: str,
    value: str | None,
    category_values: dict,
):
    if value is None:
        return UNKNOWN_CATEGORY

    value = re.sub(r"\s+", " ", value).strip()

    if not value:
        return UNKNOWN_CATEGORY

    normalized = value.casefold()

    known_categories = category_values.get(
        feature,
        [],
    )

    for category in known_categories:
        if category.casefold() == normalized:
            return category

    if feature == "cpu_tier":
        candidates = [
            category
            for category in known_categories
            if re.search(
                rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])",
                category.casefold(),
            )
        ]

        if len(candidates) == 1:
            return candidates[0]

    return UNKNOWN_CATEGORY


def normalize_specs(
    laptop_specs: dict,
    category_values: dict,
) -> dict:
    normalized = laptop_specs.copy()

    for feature in CATEGORICAL_FEATURES:
        normalized[feature] = normalize_category(
            feature,
            normalized.get(feature),
            category_values,
        )

    return normalized


def predict_price(
    model,
    laptop_specs: dict,
    category_values: dict,
) -> float:
    normalized_specs = normalize_specs(
        laptop_specs,
        category_values,
    )

    input_data = pd.DataFrame(
        [
            {
                feature: normalized_specs[feature]
                for feature in FEATURES
            }
        ],
        columns=FEATURES,
    )

    for feature in NUMERICAL_FEATURES:
        input_data[feature] = pd.to_numeric(
            input_data[feature],
            errors="raise",
        ).astype("float64")

    prediction = model.predict(input_data)

    return float(prediction[0])


def format_rupiah(value: float) -> str:
    return f"Rp{value:,.0f}".replace(",", ".")


class LaptopSpecs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brand: str | None = None
    cpu_tier: str | None = None
    cpu_gen: float | None = Field(default=None, ge=-1)
    ram_gb: float = Field(gt=0)
    storage_type: str | None = None
    storage_gb: float = Field(gt=0)
    gpu_tier: str | None = None

    @field_validator(
        "brand",
        "cpu_tier",
        "storage_type",
        "gpu_tier",
        mode="before",
    )
    @classmethod
    def clean_string(cls, value):
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError(
                "Value must be a string or null."
            )

        return value.strip()


class PredictionResponse(BaseModel):
    model: str
    estimated_price: float
    estimated_price_rounded: int
    formatted_price: str
    currency: str


class HealthResponse(BaseModel):
    status: str
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = load_model()

    app.state.model = model
    app.state.category_values = get_category_values(model)

    yield

    app.state.model = None
    app.state.category_values = None


app = FastAPI(
    title="Laptop Price Prediction API",
    description=(
        "REST API for predicting used laptop prices "
        "using a trained Random Forest Regressor V2 model."
    ),
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://laptop-price-prediction-rfr.nassjourney.workers.dev/"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/", tags=["General"])
def root():
    return {
        "message": "Laptop Price Prediction API",
        "version": app.version,
        "documentation": "/docs",
        "health": "/health",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["General"],
)
def health():
    if getattr(app.state, "model", None) is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded.",
        )

    return HealthResponse(
        status="healthy",
        model="RandomForestRegressor V2",
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
)
def predict(laptop: LaptopSpecs):
    model = getattr(app.state, "model", None)
    category_values = getattr(
        app.state,
        "category_values",
        None,
    )

    if model is None or category_values is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    try:
        predicted_price = predict_price(
            model,
            laptop.model_dump(),
            category_values,
        )

        rounded_price = round(predicted_price)

        return PredictionResponse(
            model="RandomForestRegressor V2",
            estimated_price=predicted_price,
            estimated_price_rounded=rounded_price,
            formatted_price=format_rupiah(
                predicted_price
            ),
            currency="IDR",
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "An error occurred while predicting "
                "the laptop price."
            ),
        ) from error
