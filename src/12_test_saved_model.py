import joblib
import pandas as pd


# --------------------------------------------------
# 1. Load saved model
# --------------------------------------------------

model = joblib.load("models/final_model.joblib")

print("Saved model loaded successfully!")


# --------------------------------------------------
# 2. Create a sample flight
# --------------------------------------------------

sample_flight = pd.DataFrame({
    "distance_km": [2000],
    "payload_tonnes": [12.0],
    "headwind_kts": [10],
    "cruise_altitude_ft": [35000],
    "aircraft_type": ["B737"]
})


# --------------------------------------------------
# 3. Make prediction
# --------------------------------------------------

prediction = model.predict(sample_flight)


# --------------------------------------------------
# 4. Display prediction
# --------------------------------------------------

print("\nSample Flight:")
print(sample_flight)

print(
    f"\nPredicted Fuel Consumption: "
    f"{prediction[0]:.2f} kg"
)