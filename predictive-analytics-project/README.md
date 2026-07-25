# Predictive Analytics Using Historical Data

A complete, end-to-end forecasting project: clean historical time-series data, engineer features, train and compare multiple predictive models (regression + classical time-series), evaluate accuracy with standard metrics, and visualize the results.

Built as a learning project covering **predictive modeling, trend analysis, and data-driven forecasting.**

## What it does

Given a daily historical sales dataset, the pipeline:

1. **Cleans & preprocesses** the data — handles missing values (time-based interpolation) and outliers (IQR capping)
2. **Engineers features** — calendar features (day of week, month, weekend flag) and time-series features (lags, rolling averages)
3. **Trains three forecasting models:**
   - Linear Regression (trend + calendar/lag features)
   - Random Forest Regressor (non-linear relationships)
   - ARIMA (classical time-series model on the raw series)
4. **Evaluates accuracy** on a held-out 90-day test period using MAE, RMSE, MAPE, and R²
5. **Visualizes** the historical trend, seasonality patterns, forecast vs. actual, residuals, and model comparison

## Results (on the included sample dataset)

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| **Linear Regression** | **62.71** | **80.52** | **5.89%** | **0.647** |
| Random Forest | 78.69 | 98.50 | 7.00% | 0.472 |
| ARIMA | 104.88 | 124.93 | 9.55% | 0.150 |

Linear Regression wins here because the engineered calendar + lag features capture the trend and seasonality directly, which plain ARIMA has to infer purely from the series' own autocorrelation. This is a common real-world result — feature-rich regression often beats classical time-series models when you have informative external/calendar signals available.

*(Your own dataset will produce different numbers — that's the point of running the pipeline.)*

## Project structure

```
predictive-analytics-project/
├── data/
│   ├── generate_data.py        # creates the synthetic historical dataset
│   ├── raw_sales_data.csv      # raw historical data (generated)
│   └── processed_sales_data.csv# cleaned + feature-engineered data (generated)
├── src/
│   ├── preprocess.py           # cleaning, outlier handling, feature engineering
│   ├── train_models.py         # trains Linear Regression, Random Forest, ARIMA
│   ├── evaluate.py             # computes MAE / RMSE / MAPE / R²
│   └── visualize.py            # generates all charts
├── outputs/
│   ├── figures/                # PNG charts (generated)
│   └── metrics/                # CSV metrics + trained model files (generated)
├── main.py                     # runs the full pipeline end-to-end
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone <your-repo-url>
cd predictive-analytics-project
pip install -r requirements.txt
python main.py
```

That single command runs the entire pipeline — from data generation through cleaning, training, evaluation, and chart generation — and prints a step-by-step log.

Outputs land in:
- `outputs/figures/` — 5 PNG charts
- `outputs/metrics/` — `predictions.csv`, `model_comparison.csv`, and saved `.joblib` model files

### Using your own data

Replace the `generate_sales_data()` call in `main.py` with your own data load, as long as the result is a DataFrame with a `date` column and a `sales` (or renamed target) column. Everything downstream — cleaning, feature engineering, training, evaluation, and plotting — works unchanged. You'll want to rename the `TARGET_COL` in `src/train_models.py` if your target column isn't called `sales`.

## Charts generated

| File | What it shows |
|---|---|
| `historical_trend.png` | Full cleaned daily sales history |
| `seasonality.png` | Average sales by day-of-week and by month |
| `forecast_comparison.png` | Actual vs. predicted sales for all 3 models over the test period |
| `residuals.png` | Prediction error over time for the best-performing model |
| `metrics_comparison.png` | Bar-chart comparison of MAE / RMSE / MAPE across models |

## Methodology notes

- **Chronological train/test split** — the last 90 days are held out for testing. Time-series data is never randomly shuffled for evaluation, since that would let the model "see the future" during training.
- **Missing values** are filled with linear time-based interpolation rather than mean/median fill, since it respects the underlying trend of sequential data.
- **Outliers** are capped (not dropped) using the IQR method, to preserve a continuous daily series required for lag/rolling features and ARIMA.
- **Lag & rolling features** (`lag_1`, `lag_7`, `rolling_mean_7`, `rolling_std_7`) give the regression models access to recent momentum, similar to what ARIMA captures through autoregression.

## Possible extensions

- Add Facebook Prophet or a gradient-boosted model (XGBoost/LightGBM) to the comparison
- Add SARIMA to capture ARIMA's seasonal component explicitly
- Cross-validate with multiple rolling train/test windows instead of a single split
- Swap in a real dataset (e.g., retail sales, stock prices, energy demand) from Kaggle or a public API
- Wrap the best model in a small Flask/FastAPI endpoint for live predictions

## Tech stack

Python · pandas · NumPy · scikit-learn · statsmodels · matplotlib · seaborn

## License

MIT — free to use and adapt.
