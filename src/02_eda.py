import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/flight_fuel_logs.csv")


# --------------------------------------------------
# 1. Distribution of target variable
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.histplot(df["fuel_kg"], kde=True)
plt.title("Distribution of Fuel Consumption")
plt.xlabel("Fuel (kg)")
plt.ylabel("Number of Flights")
plt.show()


# --------------------------------------------------
# 2. Fuel vs Distance
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="distance_km", y="fuel_kg")
plt.title("Fuel Consumption vs Distance")
plt.xlabel("Distance (km)")
plt.ylabel("Fuel (kg)")
plt.show()


# --------------------------------------------------
# 3. Fuel vs Payload
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="payload_tonnes", y="fuel_kg")
plt.title("Fuel Consumption vs Payload")
plt.xlabel("Payload (tonnes)")
plt.ylabel("Fuel (kg)")
plt.show()


# --------------------------------------------------
# 4. Fuel vs Headwind
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="headwind_kts", y="fuel_kg")
plt.title("Fuel Consumption vs Headwind")
plt.xlabel("Headwind (knots)")
plt.ylabel("Fuel (kg)")
plt.show()


# --------------------------------------------------
# 5. Fuel vs Cruise Altitude
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="cruise_altitude_ft", y="fuel_kg")
plt.title("Fuel Consumption vs Cruise Altitude")
plt.xlabel("Cruise Altitude (ft)")
plt.ylabel("Fuel (kg)")
plt.show()


# --------------------------------------------------
# 6. Aircraft type vs Fuel
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="aircraft_type", y="fuel_kg")
plt.title("Fuel Consumption by Aircraft Type")
plt.xlabel("Aircraft Type")
plt.ylabel("Fuel (kg)")
plt.xticks(rotation=45)
plt.show()


# --------------------------------------------------
# 7. Correlation matrix
# --------------------------------------------------

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()


# --------------------------------------------------
# 8. Aircraft type counts
# --------------------------------------------------

print("\nAircraft Type Distribution:")
print(df["aircraft_type"].value_counts())