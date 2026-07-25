"""
generate_data.py
-----------------
Generates a realistic synthetic daily retail sales dataset with:
  - a long-term upward trend
  - weekly seasonality (weekend spikes)
  - yearly seasonality (holiday season boost)
  - random noise
  - a handful of missing values and outliers (to make preprocessing meaningful)

Run this once to create data/raw_sales_data.csv. In a real project you would
replace this step with loading your own historical dataset (CSV, database
export, API pull, etc.) — everything downstream (preprocessing, modeling,
evaluation) works the same way regardless of the data source.
"""

import numpy as np
import pandas as pd

def generate_sales_data(start_date="2021-01-01", periods=1460, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=periods, freq="D")

    t = np.arange(periods)

    # 1. Long-term upward trend (business growth)
    trend = 500 + 0.35 * t

    # 2. Weekly seasonality — weekends sell more
    day_of_week = dates.dayofweek
    weekly_pattern = np.where(day_of_week >= 5, 180, 0)

    # 3. Yearly seasonality — Nov/Dec holiday boost, summer dip
    day_of_year = dates.dayofyear
    yearly_pattern = 150 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    holiday_boost = np.where((dates.month == 11) | (dates.month == 12), 220, 0)

    # 4. Random noise
    noise = rng.normal(0, 60, periods)

    sales = trend + weekly_pattern + yearly_pattern + holiday_boost + noise
    sales = np.clip(sales, 50, None)

    df = pd.DataFrame({"date": dates, "sales": sales.round(2)})

    # Inject some missing values (simulate real-world gaps)
    missing_idx = rng.choice(periods, size=int(periods * 0.02), replace=False)
    df.loc[missing_idx, "sales"] = np.nan

    # Inject a few outliers (simulate data entry errors / one-off events)
    outlier_idx = rng.choice(periods, size=8, replace=False)
    df.loc[outlier_idx, "sales"] = df.loc[outlier_idx, "sales"] * rng.uniform(2.5, 4, 8)

    return df

if __name__ == "__main__":
    df = generate_sales_data()
    df.to_csv("data/raw_sales_data.csv", index=False)
    print(f"Generated {len(df)} rows -> data/raw_sales_data.csv")
    print(df.head())
    print(f"\nMissing values: {df['sales'].isna().sum()}")
