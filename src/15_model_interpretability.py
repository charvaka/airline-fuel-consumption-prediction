from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso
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
OUTPUT_DIRECTORY = Path("outputs/interpretability")
N_REPEATS = 30


def build_final_model():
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


def save_importance_plot(importance_table):
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    plot_data = importance_table.sort_values("Importance", ascending=True)
    plt.figure(figsize=(9, 6))
    plt.barh(
        plot_data["Feature"],
        plot_data["Importance"],
        xerr=plot_data["Standard deviation"],
        capsize=3,
    )
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Decrease in negative MAE after permutation")
    plt.ylabel("Original feature")
    plt.title("Permutation Importance for Fuel Prediction")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTORY / "permutation_importance.png", dpi=150)
    plt.close()


def main():
    df = pd.read_csv(Path("data") / "flight_fuel_logs.csv")
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = build_final_model()
    model.fit(X_train, y_train)

    # Permuting raw test columns keeps each categorical feature interpretable as one input.
    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=N_REPEATS,
        random_state=42,
    )
    importance_table = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance": importance.importances_mean,
            "Standard deviation": importance.importances_std,
        }
    ).sort_values("Importance", ascending=False)

    save_importance_plot(importance_table)

    print("\nStage 4 Model Interpretability")
    print("=" * 75)
    print(f"Training observations: {len(X_train)}")
    print(f"Held-out test observations: {len(X_test)}")
    print(f"Model: Lasso Regression (alpha=1)")
    print("Scoring: negative mean absolute error")
    print(f"Permutation repeats per feature: {N_REPEATS}")
    print("\nPermutation importance results")
    print(importance_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nChart saved to: {OUTPUT_DIRECTORY / 'permutation_importance.png'}")
    print(
        "\nInterpretation: permutation importance measures the change in model "
        "performance when one feature is shuffled while the other test features "
        "remain unchanged. With negative MAE scoring, a positive value means that "
        "shuffling the feature worsened the model's MAE. This is different from "
        "Pearson correlation: correlation measures a pairwise linear relationship "
        "with the target, while permutation importance measures the fitted model's "
        "dependence on a feature in the presence of the other features. The small "
        "120-observation dataset means these values should be interpreted cautiously."
    )


if __name__ == "__main__":
    main()
