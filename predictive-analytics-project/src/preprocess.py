"""
preprocess.py
-------------
Cleans the raw historical dataset and engineers features used by the
prediction models:
  - parses dates, sorts chronologically
  - fills missing values via time-based interpolation
  - caps outliers using the IQR method
  - engineers calendar features (day of week, month, is_weekend, etc.)
  - engineers lag features and rolling statistics for the regression model
"""

import numpy as np
import pandas as pd


def load_raw_data(path="data/raw_sales_data.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def clean_data(df):
    df = df.copy()

    # --- Handle missing values: time-based interpolation is more accurate
    # than mean/median fill for sequential data because it respects trend.
    df["sales"] = df["sales"].interpolate(method="linear", limit_direction="both")

    # --- Handle outliers with the IQR method (cap, don't drop, to preserve
    # the continuous daily time series required for forecasting).
    q1, q3 = df["sales"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["sales"] = df["sales"].clip(lower=lower, upper=upper)

    return df


def engineer_features(df):
    df = df.copy()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["year"] = df["date"].dt.year
    df["time_index"] = np.arange(len(df))  # numeric trend feature

    # Lag features: yesterday's and last week's sales are strong predictors
    df["lag_1"] = df["sales"].shift(1)
    df["lag_7"] = df["sales"].shift(7)

    # Rolling statistics smooth out short-term noise
    df["rolling_mean_7"] = df["sales"].shift(1).rolling(window=7).mean()
    df["rolling_std_7"] = df["sales"].shift(1).rolling(window=7).std()

    df = df.dropna().reset_index(drop=True)
    return df


def run_preprocessing(raw_path="data/raw_sales_data.csv",
                       out_path="data/processed_sales_data.csv"):
    df = load_raw_data(raw_path)
    df = clean_data(df)
    df = engineer_features(df)
    df.to_csv(out_path, index=False)
    print(f"Preprocessed data saved -> {out_path} ({len(df)} rows, {df.shape[1]} columns)")
    return df


if __name__ == "__main__":
    run_preprocessing()
