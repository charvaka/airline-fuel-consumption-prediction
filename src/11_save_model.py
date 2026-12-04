import pandas as pd
import joblib

from db_config import create_mysql_engine

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso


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
# 5. Feature types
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
# 6. Preprocessing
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
# 7. Final model
# --------------------------------------------------

final_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            Lasso(
                alpha=1,       # CHANGE THIS if tuning found another value
                max_iter=10000
            )
        )
    ]
)


# --------------------------------------------------
# 8. Train final model
# --------------------------------------------------

final_model.fit(X_train, y_train)


# --------------------------------------------------
# 9. Save complete pipeline
# --------------------------------------------------

joblib.dump(
    final_model,
    "models/final_model.joblib"
)

print("Final model saved successfully!")
print("Location: models/final_model.joblib")