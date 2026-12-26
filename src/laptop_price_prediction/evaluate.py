
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from laptop_price_prediction.config import (
    DATASET_PATH,
    FEATURES,
    ID_COLUMN,
    METADATA_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    PLOT_DIR,
    RANDOM_STATE,
    SPLIT_PATH,
    TARGET,
)
from laptop_price_prediction.data import load_dataset


def load_test_data() -> tuple[pd.DataFrame, pd.Series]:
    df = load_dataset()

    split_df = pd.read_csv(SPLIT_PATH)

    if ID_COLUMN not in split_df.columns:
        raise ValueError(
            f"Missing column '{ID_COLUMN}' in split file."
        )

    if "split" not in split_df.columns:
        raise ValueError(
            "Missing 'split' column in split file."
        )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Dataset contains duplicate ad_id values."
        )

    if split_df[ID_COLUMN].duplicated().any():
        raise ValueError(
            "Split file contains duplicate ad_id values."
        )

    merged = df.merge(
        split_df[[ID_COLUMN, "split"]],
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )

    if merged["split"].isna().any():
        raise ValueError(
            "Some dataset records do not have a split assignment."
        )

    test_df = merged.loc[
        merged["split"] == "test"
    ].copy()

    if test_df.empty:
        raise ValueError(
            "Test dataset is empty."
        )

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    return test_df, X_test, y_test


def calculate_metrics(
    y_actual: pd.Series,
    y_predicted: np.ndarray,
) -> dict:
    return {
        "mae": float(
            mean_absolute_error(
                y_actual,
                y_predicted,
            )
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_actual,
                    y_predicted,
                )
            )
        ),
        "r2": float(
            r2_score(
                y_actual,
                y_predicted,
            )
        ),
    }


def save_predictions(
    test_df: pd.DataFrame,
    y_actual: pd.Series,
    y_predicted: np.ndarray,
) -> pd.DataFrame:
    predictions_df = pd.DataFrame(
        {
            ID_COLUMN: test_df[ID_COLUMN].values,
            "actual_price": y_actual.values,
            "predicted_price": y_predicted,
        }
    )

    predictions_df["absolute_error"] = (
        predictions_df["actual_price"]
        - predictions_df["predicted_price"]
    ).abs()

    predictions_df["residual"] = (
        predictions_df["actual_price"]
        - predictions_df["predicted_price"]
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    return predictions_df


def calculate_feature_importance(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    return importance_df


def plot_actual_vs_predicted(
    y_actual: pd.Series,
    y_predicted: np.ndarray,
) -> None:
    plt.figure(figsize=(9, 7))

    plt.scatter(
        y_actual,
        y_predicted,
        alpha=0.55,
    )

    min_value = min(
        y_actual.min(),
        y_predicted.min(),
    )

    max_value = max(
        y_actual.max(),
        y_predicted.max(),
    )

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        linewidth=2,
        label="Perfect prediction",
    )

    plt.xlabel("Actual Price (IDR)")
    plt.ylabel("Predicted Price (IDR)")
    plt.title("Actual vs Predicted Laptop Prices")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.ticklabel_format(
        style="plain",
        axis="both",
    )
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_residual_distribution(
    predictions_df: pd.DataFrame,
) -> None:
    plt.figure(figsize=(9, 6))

    plt.hist(
        predictions_df["residual"],
        bins=30,
        edgecolor="black",
        alpha=0.75,
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=2,
        label="Zero residual",
    )

    plt.xlabel("Residual (IDR)")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.ticklabel_format(
        style="plain",
        axis="x",
    )
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "residual_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_feature_importance(
    importance_df: pd.DataFrame,
) -> None:
    plot_df = importance_df.sort_values(
        by="importance_mean",
        ascending=True,
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        capsize=4,
    )

    plt.xlabel("Decrease in Model Performance (MAE)")
    plt.ylabel("Feature")
    plt.title("Permutation Feature Importance")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "permutation_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Data split not found: {SPLIT_PATH}"
        )

    print("=" * 60)
    print("LAPTOP PRICE PREDICTION - MODEL EVALUATION")
    print("=" * 60)

    print(f"Dataset: {DATASET_PATH.name}")

    model = joblib.load(MODEL_PATH)

    test_df, X_test, y_test = load_test_data()

    print(f"Test samples: {len(test_df):,}")

    print("\nGenerating predictions...")
    y_predicted = model.predict(X_test)

    metrics = calculate_metrics(
        y_test,
        y_predicted,
    )

    predictions_df = save_predictions(
        test_df,
        y_test,
        y_predicted,
    )

    print("Calculating permutation feature importance...")

    importance_df = calculate_feature_importance(
        model,
        X_test,
        y_test,
    )

    print("Generating visualizations...")

    plot_actual_vs_predicted(
        y_test,
        y_predicted,
    )

    plot_residual_distribution(
        predictions_df,
    )

    plot_feature_importance(
        importance_df,
    )

    evaluation_df = pd.DataFrame(
        [
            {
                "model": "RandomForestRegressor",
                "dataset": DATASET_PATH.name,
                "test_samples": len(test_df),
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

    metadata = {}

    if METADATA_PATH.exists():
        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

    metadata["test_metrics"] = metrics
    metadata["feature_importance_method"] = (
        "Permutation Importance"
    )
    metadata["feature_importance_repeats"] = 10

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
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(f"MAE: Rp{metrics['mae']:,.0f}")
    print(f"RMSE: Rp{metrics['rmse']:,.0f}")
    print(f"R²: {metrics['r2']:.4f}")

    print("\nPermutation Feature Importance:")
    print(
        importance_df.to_string(
            index=False,
            formatters={
                "importance_mean": lambda value: f"{value:,.2f}",
                "importance_std": lambda value: f"{value:,.2f}",
            },
        )
    )

    print("\nSaved artifacts:")
    print(f"Predictions: {OUTPUT_DIR / 'predictions.csv'}")
    print(
        f"Evaluation: "
        f"{OUTPUT_DIR / 'evaluation_metrics.csv'}"
    )
    print(
        f"Feature importance: "
        f"{OUTPUT_DIR / 'feature_importance.csv'}"
    )
    print(f"Plots: {PLOT_DIR}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
