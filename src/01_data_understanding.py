import pandas as pd

# Load the dataset
df = pd.read_csv("data/flight_fuel_logs.csv")

# 1. Shape
print("Shape:")
print(df.shape)

# 2. First 5 rows
print("\nFirst 5 rows:")
print(df.head())

# 3. Column names
print("\nColumns:")
print(df.columns.tolist())

# 4. Data types
print("\nData Types:")
print(df.dtypes)

# 5. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 6. Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 7. Summary statistics
print("\nSummary Statistics:")
print(df.describe())