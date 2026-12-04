from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


FEATURES = [
    "distance_km",
    "payload_tonnes",
    "headwind_kts",
    "cruise_altitude_ft",
    "aircraft_type",
]
TARGET = "fuel_kg"
NUMERICAL_FEATURES = [
    "distance_km",
    "payload_tonnes",
    "headwind_kts",
    "cruise_altitude_ft",
]
CATEGORICAL_FEATURES = ["aircraft_type"]
INTERACTIONS = {
    "distance_x_payload": ("distance_km", "payload_tonnes"),
    "distance_x_headwind": ("distance_km", "headwind_kts"),
    "payload_x_headwind": ("payload_tonnes", "headwind_kts"),
}
CV_FOLDS = 5
MEANINGFUL_IMPROVEMENT = 0.01


def add_interactions(data, interaction_names):
    """Add selected interactions while preserving the original feature columns."""
    result = data.copy()
    for name in interaction_names:
        first_feature, second_feature = INTERACTIONS[name]
        result[name] = result[first_feature] * result[second_feature]
    return result


def build_model(interaction_names=()):
    interaction_names = tuple(interaction_names)
    numerical_features = NUMERICAL_FEATURES + list(interaction_names)
    steps = []

    if interaction_names:
        steps.append(
            (
                "feature_engineering",
                FunctionTransformer(
                    add_interactions,
                    kw_args={"interaction_names": interaction_names},
                    validate=False,
                ),
            )
        )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    steps.extend(
        [
            ("preprocessor", preprocessor),
            ("regressor", Lasso(alpha=1, max_iter=10000)),
        ]
    )
    return Pipeline(steps=steps)


def calculate_test_metrics(actual, predicted):
    return {
        "Test MAE": mean_absolute_error(actual, predicted),
        "Test RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "Test R2": r2_score(actual, predicted),
    }


def evaluate_experiment(name, interaction_names, X_train, X_test, y_train, y_test, cv):
    model = build_model(interaction_names)
    cv_mae = -cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
    ).mean()

    model.fit(X_train, y_train)
    test_metrics = calculate_test_metrics(y_test, model.predict(X_test))
    return {
        "Experiment": name,
        "Interactions": ", ".join(interaction_names) or "None",
        "CV MAE": cv_mae,
        **test_metrics,
    }


def main():
    df = pd.read_csv(Path("data") / "flight_fuel_logs.csv")
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    experiments = {
        "Baseline full-feature Lasso": (),
        "Distance x payload": ("distance_x_payload",),
        "Distance x headwind": ("distance_x_headwind",),
        "Payload x headwind": ("payload_x_headwind",),
        "All interactions": tuple(INTERACTIONS),
    }
    results = pd.DataFrame(
        [
            evaluate_experiment(
                name, interaction_names, X_train, X_test, y_train, y_test, cv
            )
            for name, interaction_names in experiments.items()
        ]
    )

    baseline_cv_mae = results.loc[0, "CV MAE"]
    results["CV improvement vs baseline"] = (
        (baseline_cv_mae - results["CV MAE"]) / baseline_cv_mae
    )
    results["Decision"] = np.where(
        results["Experiment"] == "Baseline full-feature Lasso",
        "Baseline",
        np.where(
            results["CV improvement vs baseline"] >= MEANINGFUL_IMPROVEMENT,
            "Retain for consideration",
            "Reject",
        ),
    )

    print("\nStage 3 Controlled Feature Engineering")
    print("=" * 100)
    print(f"Training observations: {len(X_train)}")
    print(f"Test observations: {len(X_test)}")
    print(f"Cross-validation: {CV_FOLDS}-fold on training data only")
    print(f"Meaningful improvement threshold: {MEANINGFUL_IMPROVEMENT:.0%} CV MAE")
    print("\nExperiment results")
    print(
        results.to_string(
            index=False,
            formatters={
                "CV MAE": "{:.4f}".format,
                "Test MAE": "{:.4f}".format,
                "Test RMSE": "{:.4f}".format,
                "Test R2": "{:.4f}".format,
                "CV improvement vs baseline": "{:.2%}".format,
            },
        )
    )

    engineered_results = results.iloc[1:]
    retained = engineered_results.loc[
        engineered_results["Decision"] == "Retain for consideration", "Experiment"
    ].tolist()
    if retained:
        print("\nFeature-engineering conclusion: interactions exceeded the predeclared "
              "CV MAE threshold and are retained for consideration.")
        print(f"Retained experiments: {', '.join(retained)}")
    else:
        print("\nFeature-engineering conclusion: no interaction exceeded the predeclared "
              "CV MAE threshold, so the original full-feature model is retained.")
    print(
        "The test set was used only after CV-based comparison and was not used to "
        "select interactions. A training-score improvement alone was not used as "
        "a retention criterion."
    )


if __name__ == "__main__":
    main()
