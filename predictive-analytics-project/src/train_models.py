"""
train_models.py
----------------
Trains and compares two families of forecasting models on the processed
historical dataset:

  1. Regression-based models (Linear Regression, Random Forest) using
     engineered calendar + lag features.
  2. A classical time-series model (ARIMA) using only the sales series
     itself.

The last N days are held out as a test set (chronological split — never
shuffle time-series data) so we can honestly evaluate forecast accuracy.
"""

import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "time_index", "day_of_week", "is_weekend", "month",
    "day_of_year", "lag_1", "lag_7", "rolling_mean_7", "rolling_std_7",
]
TARGET_COL = "sales"
TEST_DAYS = 90  # forecast horizon held out for evaluation


def chronological_split(df, test_days=TEST_DAYS):
    train = df.iloc[:-test_days].reset_index(drop=True)
    test = df.iloc[-test_days:].reset_index(drop=True)
    return train, test


def train_linear_regression(train, test):
    model = LinearRegression()
    model.fit(train[FEATURE_COLS], train[TARGET_COL])
    preds = model.predict(test[FEATURE_COLS])
    return model, preds


def train_random_forest(train, test):
    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, random_state=42, n_jobs=-1
    )
    model.fit(train[FEATURE_COLS], train[TARGET_COL])
    preds = model.predict(test[FEATURE_COLS])
    return model, preds


def train_arima(train, test, order=(5, 1, 2)):
    model = ARIMA(train[TARGET_COL], order=order)
    fitted = model.fit()
    preds = fitted.forecast(steps=len(test))
    return fitted, np.asarray(preds)


def run_training(processed_path="data/processed_sales_data.csv"):
    df = pd.read_csv(processed_path, parse_dates=["date"])
    train, test = chronological_split(df)

    results = {}

    lr_model, lr_preds = train_linear_regression(train, test)
    results["Linear Regression"] = lr_preds

    rf_model, rf_preds = train_random_forest(train, test)
    results["Random Forest"] = rf_preds

    arima_model, arima_preds = train_arima(train, test)
    results["ARIMA"] = arima_preds

    # Persist trained sklearn models for reuse
    joblib.dump(lr_model, "outputs/metrics/linear_regression.joblib")
    joblib.dump(rf_model, "outputs/metrics/random_forest.joblib")

    predictions_df = pd.DataFrame({"date": test["date"], "actual": test[TARGET_COL]})
    for name, preds in results.items():
        predictions_df[name] = preds
    predictions_df.to_csv("outputs/metrics/predictions.csv", index=False)

    print(f"Trained 3 models. Test set: {len(test)} days.")
    print("Predictions saved -> outputs/metrics/predictions.csv")
    return train, test, results


if __name__ == "__main__":
    run_training()
