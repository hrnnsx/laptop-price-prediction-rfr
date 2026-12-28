
import joblib
import pandas as pd

from laptop_price_prediction.config import (
    FEATURES,
    MODEL_PATH,
    NUMERICAL_FEATURES,
)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_price(
    model,
    laptop_specs: dict,
) -> float:
    missing_features = [
        feature
        for feature in FEATURES
        if feature not in laptop_specs
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    input_data = pd.DataFrame(
        [
            {
                feature: laptop_specs[feature]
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


def main():
    model = load_model()

    laptop_specs = {
        "brand": "Lenovo",
        "cpu_tier": "Core i5",
        "cpu_gen": 12,
        "ram_gb": 16,
        "storage_type": "SSD",
        "storage_gb": 512,
        "gpu_tier": "Integrated",
    }

    predicted_price = predict_price(
        model,
        laptop_specs,
    )

    print("=" * 50)
    print("LAPTOP PRICE PREDICTION")
    print("=" * 50)

    print("\nLaptop specifications:")

    for feature, value in laptop_specs.items():
        print(f"{feature}: {value}")

    print("\nPrediction result:")
    print(
        f"Estimated price: "
        f"{format_rupiah(predicted_price)}"
    )

    print("=" * 50)


if __name__ == "__main__":
    main()
