
import joblib
import math
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Airline Fuel Consumption Predictor",
    page_icon="✈️",
    layout="wide",
)


# --------------------------------------------------
# Model configuration and loading
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_model.joblib"

# Observed ranges in the project's training dataset.
# These are warnings, not guaranteed operational limits.
TRAINING_RANGES = {
    "distance_km": (380.0, 3910.0),
    "payload_tonnes": (6.0, 17.9),
    "headwind_kts": (-10.0, 20.0),
    "cruise_altitude_ft": (31000.0, 39000.0),
}

AIRCRAFT_TYPES = ["B737", "A320"]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(
        "Unable to load the trained machine learning model. "
        "Please check that models/final_model.joblib exists "
        "and that the required Python packages are installed."
    )
    st.exception(error)
    st.stop()


# --------------------------------------------------
# Application title
# --------------------------------------------------

st.title("Airline Fuel Consumption Predictor")

st.write(
    "Predict estimated aircraft fuel consumption from flight "
    "characteristics using a trained regression model."
)

st.caption(
    "Portfolio demonstration based on the project's "
    "120-row flight fuel dataset."
)


# --------------------------------------------------
# Reusable functions
# --------------------------------------------------

def build_input(
    distance_value,
    payload_value,
    headwind_value,
    altitude_value,
    aircraft_value,
):
    """Build a model input DataFrame with the expected feature names."""

    return pd.DataFrame(
        {
            "distance_km": [distance_value],
            "payload_tonnes": [payload_value],
            "headwind_kts": [headwind_value],
            "cruise_altitude_ft": [altitude_value],
            "aircraft_type": [aircraft_value],
        }
    )


def validate_inputs(values):
    """Validate numerical inputs before making predictions."""

    if not all(math.isfinite(value) for value in values):
        return "All numerical inputs must be finite values."

    distance_value, payload_value, headwind_value, altitude_value = values

    if distance_value <= 0:
        return "Distance must be greater than zero."

    if payload_value < 0:
        return "Payload cannot be negative."

    if altitude_value < 0:
        return "Cruise altitude cannot be negative."

    return None


def check_training_ranges(values):
    """Identify inputs outside the observed training-data ranges."""

    feature_names = [
        "distance_km",
        "payload_tonnes",
        "headwind_kts",
        "cruise_altitude_ft",
    ]

    warnings = []

    for feature, value in zip(feature_names, values):
        minimum, maximum = TRAINING_RANGES[feature]

        if value < minimum or value > maximum:
            warnings.append(
                f"{feature.replace('_', ' ').title()} "
                f"is outside the observed training range "
                f"({minimum:g} to {maximum:g})."
            )

    return warnings


def predict_fuel(input_data):
    """Generate a fuel consumption prediction."""

    prediction = float(model.predict(input_data)[0])

    if not math.isfinite(prediction):
        raise ValueError("The model returned an invalid prediction.")

    return prediction


# --------------------------------------------------
# Flight details
# --------------------------------------------------

st.subheader("Flight Details")

input_columns = st.columns(5)

with input_columns[0]:
    distance = st.number_input(
        "Distance (km)",
        min_value=0.0,
        value=2190.0,
        step=10.0,
    )

with input_columns[1]:
    payload = st.number_input(
        "Payload (tonnes)",
        min_value=0.0,
        value=11.45,
        step=0.1,
    )

with input_columns[2]:
    headwind = st.number_input(
        "Headwind (knots)",
        value=4.5,
        step=1.0,
    )

with input_columns[3]:
    altitude = st.number_input(
        "Cruise Altitude (ft)",
        min_value=0.0,
        value=34500.0,
        step=500.0,
    )

with input_columns[4]:
    aircraft = st.selectbox(
        "Aircraft Type",
        AIRCRAFT_TYPES,
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

st.divider()

values = (distance, payload, headwind, altitude)

validation_error = validate_inputs(values)

prediction_column, information_column = st.columns([1.25, 1])

with prediction_column:

    st.subheader("Prediction")

    if validation_error:
        st.error(validation_error)

    elif st.button(
        "Predict Fuel Consumption",
        type="primary",
    ):
        input_data = build_input(
            distance,
            payload,
            headwind,
            altitude,
            aircraft,
        )

        range_warnings = check_training_ranges(values)

        for warning in range_warnings:
            st.warning(warning)

        try:
            predicted_fuel = predict_fuel(input_data)

            st.metric(
                "Predicted Fuel Consumption",
                f"{predicted_fuel:,.2f} kg",
            )

            if range_warnings:
                st.caption(
                    "This prediction uses inputs outside one or "
                    "more observed training-data ranges and may "
                    "be less reliable."
                )

        except Exception as error:
            st.error("Unable to generate the prediction.")
            st.exception(error)


# --------------------------------------------------
# Model information
# --------------------------------------------------

with information_column:

    st.subheader("Model Information")

    st.caption(
        "Evaluation results from the held-out test set "
        "for this project dataset."
    )

    st.write("**Model:** Tuned Lasso Regression")
    st.write("**Alpha:** 1")

    metric_columns = st.columns(3)

    metric_columns[0].metric(
        "MAE",
        "87.11 kg",
    )

    metric_columns[1].metric(
        "RMSE",
        "102.70 kg",
    )

    metric_columns[2].metric(
        "R²",
        "0.9989",
    )


# --------------------------------------------------
# What-if analysis
# --------------------------------------------------

st.divider()

st.subheader("What-if Analysis")

st.caption(
    "Adjust distance, payload, and headwind while keeping "
    "altitude and aircraft type constant."
)

what_if_columns = st.columns(3)

with what_if_columns[0]:
    what_if_distance = st.number_input(
        "What-if distance (km)",
        min_value=0.0,
        value=float(distance),
        step=10.0,
    )

with what_if_columns[1]:
    what_if_payload = st.number_input(
        "What-if payload (tonnes)",
        min_value=0.0,
        value=float(payload),
        step=0.1,
    )

with what_if_columns[2]:
    what_if_headwind = st.number_input(
        "What-if headwind (knots)",
        value=float(headwind),
        step=1.0,
    )


what_if_values = (
    what_if_distance,
    what_if_payload,
    what_if_headwind,
    altitude,
)

what_if_error = validate_inputs(what_if_values)

if what_if_error:

    st.error(what_if_error)

else:

    base_range_warnings = check_training_ranges(values)
    what_if_range_warnings = check_training_ranges(what_if_values)

    if base_range_warnings or what_if_range_warnings:
        st.warning(
            "One or more current or what-if inputs are outside "
            "the observed training-data ranges. Interpret the "
            "comparison cautiously."
        )

    try:
        base_prediction = predict_fuel(
            build_input(
                distance,
                payload,
                headwind,
                altitude,
                aircraft,
            )
        )

        what_if_prediction = predict_fuel(
            build_input(
                what_if_distance,
                what_if_payload,
                what_if_headwind,
                altitude,
                aircraft,
            )
        )

        what_if_result_columns = st.columns(2)

        what_if_result_columns[0].metric(
            "Current prediction",
            f"{base_prediction:,.2f} kg",
        )

        what_if_result_columns[1].metric(
            "What-if prediction",
            f"{what_if_prediction:,.2f} kg",
            delta=(
                f"{what_if_prediction - base_prediction:+,.2f} kg"
            ),
        )

    except Exception as error:
        st.error("Unable to complete the what-if analysis.")
        st.exception(error)


# --------------------------------------------------
# Dataset insights
# --------------------------------------------------

st.divider()

insight_columns = st.columns(2)

with insight_columns[0]:

    st.subheader("Dataset Insights")

    st.write(
        "- The dataset contains 120 observations."
    )

    st.write(
        "- Distance has approximately 0.999 correlation "
        "with fuel consumption."
    )

    st.write(
        "- Distance was overwhelmingly the most influential "
        "feature in permutation importance."
    )

    st.write(
        "- Full-feature Lasso performed modestly better "
        "than the distance-only model."
    )

    st.write(
        "- Tested interaction features did not provide "
        "meaningful cross-validation improvement."
    )


# --------------------------------------------------
# Model limitations
# --------------------------------------------------

with insight_columns[1]:

    st.subheader("Limitations")

    st.warning(
        "This model was trained and evaluated on a small, "
        "structured dataset of 120 observations. The very strong "
        "performance is strongly influenced by the unusually "
        "strong distance-fuel relationship. Predictions outside "
        "the observed training-data ranges may be unreliable. "
        "Results should not be interpreted as validated real-world "
        "airline operational performance. No fuel or operational "
        "cost savings are claimed."
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Developed as a Data Science portfolio project. "
    "Predictions are estimates for educational and demonstration "
    "purposes only."
)
