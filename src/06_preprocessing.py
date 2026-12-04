import pandas as pd

from db_config import create_mysql_engine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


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
# 3. Define features and target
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
# 5. Define column types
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
# 6. Create preprocessing pipeline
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
# 7. Fit preprocessing ONLY on training data
# --------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("Original X_train shape:")
print(X_train.shape)

print("\nProcessed X_train shape:")
print(X_train_processed.shape)

print("\nOriginal X_test shape:")
print(X_test.shape)

print("\nProcessed X_test shape:")
print(X_test_processed.shape)

print("\nPreprocessing completed successfully!")