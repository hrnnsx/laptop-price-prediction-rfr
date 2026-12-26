
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline

from laptop_price_prediction.config import (
    CV_FOLDS,
    DATASET_PATH,
    FEATURES,
    ID_COLUMN,
    METADATA_PATH,
    MODEL_DIR,
    MODEL_PATH,
    N_ITER_SEARCH,
    OUTPUT_DIR,
    RANDOM_STATE,
    SPLIT_PATH,
    TARGET,
    TEST_SIZE,
)
from laptop_price_prediction.data import load_dataset
from laptop_price_prediction.preprocessing import build_preprocessor


PARAMETER_DISTRIBUTION = {
    "model__n_estimators": [200, 300, 400, 500, 600],
    "model__max_depth": [None, 10, 20, 30, 40, 50],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.5, 1.0],
    "model__bootstrap": [True],
}


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def create_data_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = df[ID_COLUMN].astype(str)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, test_indices = next(
        splitter.split(
            df[FEATURES],
            df[TARGET],
            groups=groups,
        )
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    train_ids = set(train_df[ID_COLUMN])
    test_ids = set(test_df[ID_COLUMN])

    if train_ids.intersection(test_ids):
        raise RuntimeError(
            "Data leakage detected: ad_id exists in both subsets."
        )

    split_labels = np.full(len(df), "test", dtype=object)
    split_labels[train_indices] = "train"

    split_df = pd.DataFrame(
        {
            ID_COLUMN: df[ID_COLUMN].values,
            "split": split_labels,
        }
    )

    SPLIT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_df.to_csv(
        SPLIT_PATH,
        index=False,
    )

    return train_df, test_df


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    predictions = model.predict(X_test)

    metrics = {
        "mae": float(
            mean_absolute_error(y_test, predictions)
        ),
        "rmse": float(
            np.sqrt(mean_squared_error(y_test, predictions))
        ),
        "r2": float(
            r2_score(y_test, predictions)
        ),
    }

    predictions_df = pd.DataFrame(
        {
            "actual_price": y_test.values,
            "predicted_price": predictions,
            "absolute_error": np.abs(
                y_test.values - predictions
            ),
        },
        index=y_test.index,
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    return metrics


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    print("=" * 60)
    print("LAPTOP PRICE PREDICTION - RANDOM FOREST")
    print("=" * 60)

    print(f"Dataset: {DATASET_PATH.name}")
    print(f"Total samples: {len(df):,}")
    print(f"Missing cpu_gen: {df['cpu_gen'].isna().sum():,}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print(
        f"Duplicate ad_id: "
        f"{df[ID_COLUMN].duplicated().sum():,}"
    )

    train_df, test_df = create_data_split(df)

    print("\nData split")
    print("-" * 60)
    print(f"Training samples: {len(train_df):,}")
    print(f"Testing samples: {len(test_df):,}")
    print(
        f"Training percentage: "
        f"{len(train_df) / len(df) * 100:.2f}%"
    )
    print(
        f"Testing percentage: "
        f"{len(test_df) / len(df) * 100:.2f}%"
    )

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    groups_train = train_df[ID_COLUMN].astype(str)

    if groups_train.nunique() < CV_FOLDS:
        raise ValueError(
            "Number of unique training groups is smaller "
            "than the configured CV folds."
        )

    cv = GroupKFold(
        n_splits=CV_FOLDS,
    )

    search = RandomizedSearchCV(
        estimator=build_pipeline(),
        param_distributions=PARAMETER_DISTRIBUTION,
        n_iter=N_ITER_SEARCH,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=True,
        error_score="raise",
    )

    print("\nStarting hyperparameter optimization...")
    print("-" * 60)

    search.fit(
        X_train,
        y_train,
        groups=groups_train,
    )

    best_model = search.best_estimator_

    print("\nEvaluating best model...")
    print("-" * 60)

    metrics = evaluate_model(
        best_model,
        X_test,
        y_test,
    )

    joblib.dump(
        best_model,
        MODEL_PATH,
    )

    search_results = pd.DataFrame(
        search.cv_results_
    )

    search_results.to_csv(
        OUTPUT_DIR / "hyperparameter_search.csv",
        index=False,
    )

    evaluation_df = pd.DataFrame(
        [
            {
                "model": "RandomForestRegressor",
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
            }
        ]
    )

    evaluation_df.to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False,
    )

    metadata = {
        "model": "RandomForestRegressor",
        "dataset": DATASET_PATH.name,
        "total_samples": int(len(df)),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_percentage": float(
            len(train_df) / len(df) * 100
        ),
        "test_percentage": float(
            len(test_df) / len(df) * 100
        ),
        "features": FEATURES,
        "target": TARGET,
        "group_column": ID_COLUMN,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "n_iter_search": N_ITER_SEARCH,
        "best_cv_mae": float(-search.best_score_),
        "best_parameters": search.best_params_,
        "test_metrics": metrics,
        "missing_cpu_gen": int(
            df["cpu_gen"].isna().sum()
        ),
        "duplicate_rows": int(
            df.duplicated().sum()
        ),
        "duplicate_ad_id": int(
            df[ID_COLUMN].duplicated().sum()
        ),
        "duplicate_description_check": (
            "Not performed: extracted_all.csv unavailable."
        ),
        "parallel_processing": {
            "randomized_search_n_jobs": -1,
            "random_forest_n_jobs": 1,
        },
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Best CV MAE: Rp{-search.best_score_:,.0f}")
    print(f"Test MAE: Rp{metrics['mae']:,.0f}")
    print(f"Test RMSE: Rp{metrics['rmse']:,.0f}")
    print(f"Test R²: {metrics['r2']:.4f}")

    print("\nBest parameters:")
    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print("\nSaved artifacts:")
    print(f"Model: {MODEL_PATH}")
    print(f"Split: {SPLIT_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    print(f"Predictions: {OUTPUT_DIR / 'predictions.csv'}")
    print(
        f"Evaluation: "
        f"{OUTPUT_DIR / 'evaluation_metrics.csv'}"
    )
    print(
        f"Search results: "
        f"{OUTPUT_DIR / 'hyperparameter_search.csv'}"
    )


if __name__ == "__main__":
    main()
