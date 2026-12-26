
import pandas as pd

from laptop_price_prediction.config import (
    DATASET_PATH,
    FEATURES,
    ID_COLUMN,
    TARGET,
)


REQUIRED_COLUMNS = [ID_COLUMN, *FEATURES, TARGET]


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[ID_COLUMN].isna().any():
        raise ValueError("Dataset contains missing ad_id values.")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Dataset contains duplicated ad_id values. "
            "Resolve duplicate IDs before splitting."
        )

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    if (df[TARGET] <= 0).any():
        raise ValueError(
            "Target contains non-positive prices."
        )

    for column in CATEGORICAL_FEATURES:
        if df[column].isna().any():
            raise ValueError(
                f"Categorical feature {column} contains missing values."
            )

    return df[REQUIRED_COLUMNS].copy()


from laptop_price_prediction.config import CATEGORICAL_FEATURES
