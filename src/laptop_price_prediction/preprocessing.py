from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from laptop_price_prediction.config import (
    CATEGORICAL_FEATURES,
    CPU_GEN_MISSING_VALUE,
    NUMERICAL_FEATURES,
)


def build_preprocessor() -> ColumnTransformer:
    cpu_gen_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=CPU_GEN_MISSING_VALUE,
                ),
            )
        ]
    )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "cpu_gen",
                cpu_gen_pipeline,
                ["cpu_gen"],
            ),
            (
                "numerical",
                numerical_pipeline,
                [
                    column
                    for column in NUMERICAL_FEATURES
                    if column != "cpu_gen"
                ],
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
