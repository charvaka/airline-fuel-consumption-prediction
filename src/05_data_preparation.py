import pandas as pd

from db_config import create_mysql_engine
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. MySQL connection
# --------------------------------------------------

engine = create_mysql_engine()


# --------------------------------------------------
# 2. Read data from MySQL
# --------------------------------------------------

query = """
SELECT *
FROM flight_fuel_logs
"""

df = pd.read_sql(query, engine)


# --------------------------------------------------
# 3. Separate features and target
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
# 5. Display results
# --------------------------------------------------

print("Features:")
print(X.columns.tolist())

print("\nTarget:")
print(y.name)

print("\nX_train shape:")
print(X_train.shape)

print("\nX_test shape:")
print(X_test.shape)

print("\ny_train shape:")
print(y_train.shape)

print("\ny_test shape:")
print(y_test.shape)