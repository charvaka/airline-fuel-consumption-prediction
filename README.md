# Airline Fuel Consumption Prediction
## 🚀 Live Application

Try the deployed application here:
[Open Airline Fuel Prediction App](https://airline-fuel-consumption-prediction.streamlit.app/)

## Overview

This project predicts estimated aircraft fuel consumption from flight characteristics. It demonstrates a beginner-friendly data science workflow using exploratory analysis, SQL storage, preprocessing, regression, validation, diagnostics, interpretability, and a Streamlit prediction interface.

The project is a portfolio analysis of a small, structured dataset. Its results should not be treated as validated real-world airline operational performance.

## Problem Statement

Estimate `fuel_kg` for a flight using distance, payload, headwind, cruise altitude, and aircraft type. The goal is to understand the predictive signal in the supplied data and build a reproducible regression workflow.

## Dataset

`data/flight_fuel_logs.csv` contains 120 observations and six columns:

- `distance_km`: flight distance in kilometres
- `payload_tonnes`: payload in tonnes
- `headwind_kts`: headwind in knots; the data includes negative values
- `cruise_altitude_ft`: cruise altitude in feet
- `aircraft_type`: aircraft category (`B737` or `A320`)
- `fuel_kg`: fuel consumption in kilograms and the target variable

Data checks found 0 missing values and 0 duplicate rows. Aircraft distribution is B737: 71 and A320: 49.

## Project Architecture

```text
CSV
  -> Data Understanding / EDA
  -> MySQL
  -> Preprocessing
  -> Train/Test Split
  -> Regression Models
  -> Hyperparameter Tuning
  -> Diagnostics
  -> Feature Engineering
  -> Interpretability
  -> Saved Model
  -> Streamlit Application
```

The original workflow stores and retrieves the data through MySQL for the training scripts. The diagnostics, feature-engineering experiment, and interpretability analysis use the CSV directly so they can be run locally without a database connection.

## Data Analysis

The distance-fuel Pearson correlation is approximately `0.999`. This is an important characteristic of the dataset: distance explains nearly all of the observed variation in fuel consumption. Distance was also overwhelmingly the most influential feature in held-out permutation importance.

The full-feature model performed modestly better than the distance-only model. The tested interaction features did not provide meaningful cross-validation improvement.

## Models Evaluated

- Linear Regression
- Ridge Regression
- Lasso Regression
- Tuned Ridge
- Tuned Lasso
- Distance-only Linear Regression

The final model remains the tuned Lasso configuration with `alpha=1`.

## Model Performance

The following results use the fixed 80/20 split with `random_state=42`:

| Model | MAE (kg) | RMSE (kg) | R² |
| --- | ---: | ---: | ---: |
| Full-feature Lasso, alpha=1 | 87.1146 | 102.6969 | 0.9989 |
| Distance-only Linear Regression | 104.8831 | 120.7500 | 0.9985 |

Feature-engineering experiments used 5-fold cross-validation on the training data. A 1% CV-MAE improvement was the predefined threshold for retention. The best interaction, distance × headwind, improved CV MAE by only 0.24%, so all interactions were rejected and the original model was retained.

## Interpretability

Held-out permutation importance used negative mean absolute error as its scoring metric and 30 repeats per feature:

| Feature | Mean importance | Standard deviation |
| --- | ---: | ---: |
| `distance_km` | 3598.7918 | 394.0879 |
| `cruise_altitude_ft` | 14.0156 | 13.4111 |
| `aircraft_type` | 11.8245 | 10.9270 |
| `payload_tonnes` | 11.4626 | 7.3964 |
| `headwind_kts` | 10.7984 | 8.1967 |

Permutation importance measures how much model performance changes when a feature is shuffled. It is different from Pearson correlation: correlation is a pairwise relationship with the target, while permutation importance measures the fitted model's dependence on a feature alongside the other inputs. Because this dataset has only 120 observations, the importance estimates should be interpreted cautiously.

## Installation

From the project directory on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For MySQL-backed scripts, configure the environment variables documented below and ensure the local MySQL database and `airline` schema are available.

## Environment Variables

Copy `.env.example` as a reference and set these variables in the shell or a local, untracked `.env` file:

```text
AIRLINE_DB_USER=your_mysql_username
AIRLINE_DB_PASSWORD=your_mysql_password
AIRLINE_DB_HOST=localhost
AIRLINE_DB_PORT=3306
AIRLINE_DB_NAME=airline
```

The Python scripts read these values through `src/db_config.py`. Credentials are not stored in source code.

## Running the Project

Run the data understanding and EDA scripts from the project root:

```powershell
.\.venv\Scripts\python.exe src\01_data_understanding.py
.\.venv\Scripts\python.exe src\02_eda.py
```

The MySQL workflow is:

```powershell
.\.venv\Scripts\python.exe src\03_load_to_mysql.py
.\.venv\Scripts\python.exe src\04_load_from_mysql.py
```

The remaining original training workflow is available in `src/05_data_preparation.py` through `src/13_portfolio_data_analysis.py`. The focused portfolio analyses can be run with:

```powershell
.\.venv\Scripts\python.exe src\10_model_diagnostics.py
.\.venv\Scripts\python.exe src\14_feature_engineering.py
.\.venv\Scripts\python.exe src\15_model_interpretability.py
```

## Streamlit Application

Start the application from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app loads `models/final_model.joblib` and provides flight prediction, simple what-if comparisons, model evaluation results, dataset insights, and limitations.

## MySQL Integration

`03_load_to_mysql.py` loads the CSV into a MySQL table named `flight_fuel_logs`. Scripts `04` through `11` use that table for retrieval, preparation, training, evaluation, tuning, diagnostics, and model saving. Database credentials are supplied through environment variables rather than committed to the project.

## Project Structure

```text
.
├── app.py
├── data/
│   └── flight_fuel_logs.csv
├── models/
│   └── final_model.joblib
├── outputs/
│   ├── diagnostics/
│   └── interpretability/
├── src/
│   ├── 01_data_understanding.py
│   ├── 02_eda.py
│   ├── 03_load_to_mysql.py
│   ├── 04_load_from_mysql.py
│   ├── 05_data_preparation.py
│   ├── 06_preprocessing.py
│   ├── 07_linear_regression.py
│   ├── 08_model_comparison.py
│   ├── 09_hyperparameter_tuning.py
│   ├── 10_model_diagnostics.py
│   ├── 11_save_model.py
│   ├── 12_test_saved_model.py
│   ├── 13_portfolio_data_analysis.py
│   ├── 14_feature_engineering.py
│   ├── 15_model_interpretability.py
│   └── db_config.py
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

## Limitations

- The dataset contains only 120 observations.
- The data is highly structured and has an unusually strong distance-fuel relationship.
- Only two aircraft types are represented.
- The dataset has limited real-world representativeness.
- Strong test performance does not establish real-world airline generalization.
- No actual fuel savings or operational cost savings are claimed.

## Future Improvements

- Evaluate a larger real-world dataset.
- Add more aircraft types.
- Include weather variables and engine characteristics.
- Compare performance on external validation data.
- Add a separate fuel price and cost model.

## 📸 Application Screenshots

### Application Interface
![Application Interface](screenshots/interface_airline_fuel.png)

### Fuel Prediction Result
![Prediction Result](screenshots/prediction_airline_fuel.png)

### What if analysis
![What if analysis](screenshots/whatif_airline_fuel.png)
