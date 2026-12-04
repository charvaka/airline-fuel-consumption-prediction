import pandas as pd

from db_config import create_mysql_engine

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np


# --------------------------------------------------
# 1. MySQL connection
# --------------------------------------------------

engine = create_mysql_engine()


# --------------------------------------------------
# 2. Load data from MySQL
# --------------------------------------------------

query = """
SELECT *
FROM flight_fuel_logs
"""

df = pd.read_sql(query, engine)


# --------------------------------------------------
# 3. Define X and y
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
# 5. Define feature types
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


# --------------------------------------------------
# 6. Create preprocessing
# --------------------------------------------------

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
# 7. Create complete ML pipeline
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)


# --------------------------------------------------
# 8. Train the model
# --------------------------------------------------

model.fit(X_train, y_train)

print("Linear Regression model trained successfully!")


# --------------------------------------------------
# 9. Make predictions
# --------------------------------------------------

y_pred = model.predict(X_test)


# --------------------------------------------------
# 10. Evaluate model
# --------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)


# --------------------------------------------------
# 11. Display metrics
# --------------------------------------------------

print("\nModel Performance")
print("-------------------------")

print(f"MAE  : {mae:.2f} kg")
print(f"RMSE : {rmse:.2f} kg")
print(f"R²   : {r2:.4f}")