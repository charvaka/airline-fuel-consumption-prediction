import pandas as pd
import numpy as np

from db_config import create_mysql_engine

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge, Lasso

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. MySQL connection
# --------------------------------------------------

engine = create_mysql_engine()


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

query = """
SELECT *
FROM flight_fuel_logs
"""

df = pd.read_sql(query, engine)


# --------------------------------------------------
# 3. Features and target
# --------------------------------------------------

X = df[
    [
        "distance_km",
        "payload_tonnes",
        "headwind_kts",
        "cruise_altitude_ft",
        "aircraft_type"
    ]
]

y = df["fuel_kg"]


# --------------------------------------------------
# 4. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# --------------------------------------------------
# 5. Preprocessing
# --------------------------------------------------

numerical_features = [
    "distance_km",
    "payload_tonnes",
    "headwind_kts",
    "cruise_altitude_ft"
]

categorical_features = [
    "aircraft_type"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# --------------------------------------------------
# 6. Define models
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Lasso Regression": Lasso(alpha=0.1)
}


# --------------------------------------------------
# 7. Train and evaluate
# --------------------------------------------------

results = []

for name, regressor in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# --------------------------------------------------
# 8. Display comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nModel Comparison")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)