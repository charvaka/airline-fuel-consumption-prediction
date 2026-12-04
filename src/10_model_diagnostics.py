from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES = [
    "distance_km",
    "payload_tonnes",
    "headwind_kts",
    "cruise_altitude_ft",
    "aircraft_type",
]
TARGET = "fuel_kg"
OUTPUT_DIRECTORY = Path("outputs/diagnostics")


def build_full_feature_model():
    numerical_features = [
        "distance_km",
        "payload_tonnes",
        "headwind_kts",
        "cruise_altitude_ft",
    ]
    categorical_features = ["aircraft_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Lasso(alpha=1, max_iter=10000)),
        ]
    )


def build_distance_only_model():
    preprocessor = ColumnTransformer(
        transformers=[("distance", StandardScaler(), ["distance_km"])]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def save_diagnostic_plots(y_test, y_pred, residuals):
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    minimum = min(y_test.min(), y_pred.min())
    maximum = max(y_test.max(), y_pred.max())

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred)
    plt.plot([minimum, maximum], [minimum, maximum], linestyle="--")
    plt.xlabel("Actual Fuel (kg)")
    plt.ylabel("Predicted Fuel (kg)")
    plt.title("Actual vs Predicted Fuel Consumption")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTORY / "actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals)
    plt.axhline(y=0, linestyle="--")
    plt.xlabel("Predicted Fuel (kg)")
    plt.ylabel("Residual (kg)")
    plt.title("Residuals vs Predicted Fuel")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTORY / "residuals_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=10, edgecolor="black")
    plt.xlabel("Residual (kg)")
    plt.ylabel("Number of Flights")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTORY / "residual_distribution.png", dpi=150)
    plt.close()


def main():
    df = pd.read_csv("data/flight_fuel_logs.csv")
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    full_feature_model = build_full_feature_model()
    distance_only_model = build_distance_only_model()

    # Both models are fitted only on training data; the test set is used once below.
    full_feature_model.fit(X_train, y_train)
    distance_only_model.fit(X_train[["distance_km"]], y_train)

    full_predictions = full_feature_model.predict(X_test)
    distance_predictions = distance_only_model.predict(X_test[["distance_km"]])

    full_metrics = calculate_metrics(y_test, full_predictions)
    distance_metrics = calculate_metrics(y_test, distance_predictions)
    residuals = y_test - full_predictions
    save_diagnostic_plots(y_test, full_predictions, residuals)

    comparison = pd.DataFrame(
        [distance_metrics, full_metrics],
        index=["Distance-only Linear Regression", "Full-feature Lasso (alpha=1)"],
    )

    print("\nStage 2 Model Diagnostics")
    print("=" * 70)
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations: {len(X_test)}")
    print("\nTest-set comparison")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nFull-feature residual summary")
    print(f"Mean residual: {residuals.mean():.4f} kg")
    print(f"Minimum residual: {residuals.min():.4f} kg")
    print(f"Maximum residual: {residuals.max():.4f} kg")
    print(f"\nDiagnostic plots saved to: {OUTPUT_DIRECTORY}")
    print(
        "\nInterpretation: Distance-only performance is compared with the full model "
        "on the same untouched test rows. The approximately 0.999 distance-fuel "
        "correlation means distance explains most of the variation in this small, "
        "structured dataset. Any full-model improvement shows the additional "
        "features' contribution here, but this result does not establish real-world "
        "airline generalization."
    )


if __name__ == "__main__":
    main()