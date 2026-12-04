import pandas as pd
import numpy as np

from db_config import create_mysql_engine

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge, Lasso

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
# 7. Ridge Pipeline
# --------------------------------------------------

ridge_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", Ridge())
    ]
)


# --------------------------------------------------
# 8. Ridge Hyperparameter Search
# --------------------------------------------------

ridge_params = {
    "regressor__alpha": [
        0.001,
        0.01,
        0.1,
        1,
        10,
        100
    ]
}

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=ridge_params,
    cv=5,
    scoring="neg_mean_absolute_error"
)

ridge_search.fit(X_train, y_train)


# --------------------------------------------------
# 9. Lasso Pipeline
# --------------------------------------------------

lasso_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", Lasso(max_iter=10000))
    ]
)


# --------------------------------------------------
# 10. Lasso Hyperparameter Search
# --------------------------------------------------

lasso_params = {
    "regressor__alpha": [
        0.001,
        0.01,
        0.1,
        1,
        10,
        100
    ]
}

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=lasso_params,
    cv=5,
    scoring="neg_mean_absolute_error"
)

lasso_search.fit(X_train, y_train)


# --------------------------------------------------
# 11. Display best parameters
# --------------------------------------------------

print("\nBest Ridge Parameters:")
print(ridge_search.best_params_)

print("\nBest Ridge CV MAE:")
print(-ridge_search.best_score_)


print("\nBest Lasso Parameters:")
print(lasso_search.best_params_)

print("\nBest Lasso CV MAE:")
print(-lasso_search.best_score_)


# --------------------------------------------------
# 12. Evaluate tuned models on test data
# --------------------------------------------------

models = {
    "Tuned Ridge": ridge_search.best_estimator_,
    "Tuned Lasso": lasso_search.best_estimator_
}


print("\nFinal Test Set Performance")
print("=" * 70)


for name, model in models.items():

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred
        )
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    print(f"\n{name}")

    print(f"MAE  : {mae:.4f} kg")
    print(f"RMSE : {rmse:.4f} kg")
    print(f"R²   : {r2:.4f}")