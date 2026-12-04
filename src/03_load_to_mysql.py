import pandas as pd

from db_config import create_mysql_engine


# --------------------------------------------------
# 1. Load CSV
# --------------------------------------------------

df = pd.read_csv("data/flight_fuel_logs.csv")

print("CSV loaded successfully")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")


# --------------------------------------------------
# 2. MySQL connection
# --------------------------------------------------

engine = create_mysql_engine()


# --------------------------------------------------
# 4. Test connection
# --------------------------------------------------

try:
    with engine.connect() as connection:
        print("MySQL connection successful!")

except Exception as e:
    print("MySQL connection failed.")
    print(e)
    raise


# --------------------------------------------------
# 5. Load dataframe into MySQL
# --------------------------------------------------

df.to_sql(
    name="flight_fuel_logs",
    con=engine,
    if_exists="replace",
    index=False
)

print("Dataset successfully loaded into MySQL!")
print("Table created: flight_fuel_logs")