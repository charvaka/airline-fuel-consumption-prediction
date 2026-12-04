import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# 1. LOAD DATA
# ==========================================================

df = pd.read_csv("data/flight_fuel_logs.csv")

print("=" * 70)
print("AIRLINE FUEL CONSUMPTION - PORTFOLIO DATA ANALYSIS")
print("=" * 70)


# ==========================================================
# 2. BASIC INFORMATION
# ==========================================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ==========================================================
# 3. TARGET DISTRIBUTION
# ==========================================================

print("\nFuel Consumption Statistics:")
print(df["fuel_kg"].describe())


# ==========================================================
# 4. AIRCRAFT ANALYSIS
# ==========================================================

print("\nAircraft Distribution:")
print(df["aircraft_type"].value_counts())

print("\nAverage Fuel Consumption by Aircraft:")
print(
    df.groupby("aircraft_type")["fuel_kg"]
    .agg(["count", "mean", "median", "min", "max"])
)


# ==========================================================
# 5. NUMERICAL CORRELATION
# ==========================================================

numerical_columns = [
    "distance_km",
    "payload_tonnes",
    "headwind_kts",
    "cruise_altitude_ft",
    "fuel_kg"
]

print("\nCorrelation Matrix:")
print(df[numerical_columns].corr())


# ==========================================================
# 6. CORRELATION WITH TARGET
# ==========================================================

print("\nCorrelation With Fuel Consumption:")

fuel_correlations = (
    df[numerical_columns]
    .corr()["fuel_kg"]
    .sort_values(ascending=False)
)

print(fuel_correlations)


# ==========================================================
# 7. DISTANCE VS FUEL
# ==========================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    df["distance_km"],
    df["fuel_kg"]
)

plt.xlabel("Distance (km)")
plt.ylabel("Fuel Consumption (kg)")
plt.title("Distance vs Fuel Consumption")

plt.tight_layout()
plt.show()


# ==========================================================
# 8. PAYLOAD VS FUEL
# ==========================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    df["payload_tonnes"],
    df["fuel_kg"]
)

plt.xlabel("Payload (tonnes)")
plt.ylabel("Fuel Consumption (kg)")
plt.title("Payload vs Fuel Consumption")

plt.tight_layout()
plt.show()


# ==========================================================
# 9. HEADWIND VS FUEL
# ==========================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    df["headwind_kts"],
    df["fuel_kg"]
)

plt.xlabel("Headwind (knots)")
plt.ylabel("Fuel Consumption (kg)")
plt.title("Headwind vs Fuel Consumption")

plt.tight_layout()
plt.show()


# ==========================================================
# 10. ALTITUDE VS FUEL
# ==========================================================

plt.figure(figsize=(8, 5))

plt.scatter(
    df["cruise_altitude_ft"],
    df["fuel_kg"]
)

plt.xlabel("Cruise Altitude (ft)")
plt.ylabel("Fuel Consumption (kg)")
plt.title("Cruise Altitude vs Fuel Consumption")

plt.tight_layout()
plt.show()


# ==========================================================
# 11. FUEL DISTRIBUTION
# ==========================================================

plt.figure(figsize=(8, 5))

plt.hist(
    df["fuel_kg"],
    bins=15
)

plt.xlabel("Fuel Consumption (kg)")
plt.ylabel("Number of Flights")
plt.title("Fuel Consumption Distribution")

plt.tight_layout()
plt.show()


# ==========================================================
# 12. FUEL BY AIRCRAFT
# ==========================================================

aircraft_groups = [
    df[df["aircraft_type"] == aircraft]["fuel_kg"]
    for aircraft in df["aircraft_type"].unique()
]

plt.figure(figsize=(8, 5))

plt.boxplot(
    aircraft_groups,
    tick_labels=df["aircraft_type"].unique()
)

plt.xlabel("Aircraft Type")
plt.ylabel("Fuel Consumption (kg)")
plt.title("Fuel Consumption by Aircraft Type")

plt.tight_layout()
plt.show()


print("\n" + "=" * 70)
print("PORTFOLIO DATA ANALYSIS COMPLETED")
print("=" * 70)