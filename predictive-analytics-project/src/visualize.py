"""
visualize.py
------------
Generates all charts for the project:
  1. historical_trend.png   - full cleaned historical series
  2. seasonality.png        - weekly & monthly seasonality patterns
  3. forecast_comparison.png- actual vs. predicted for all 3 models
  4. residuals.png          - residual error over time for the best model
  5. metrics_comparison.png - bar chart comparing MAE / RMSE / MAPE
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
FIG_DIR = "outputs/figures"


def plot_historical_trend(df):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["date"], df["sales"], color="#2563eb", linewidth=1)
    ax.set_title("Historical Daily Sales (Cleaned)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/historical_trend.png", dpi=150)
    plt.close(fig)


def plot_seasonality(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    weekday_avg = df.groupby("day_of_week")["sales"].mean()
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[0].bar(labels, weekday_avg.values, color="#2563eb")
    axes[0].set_title("Average Sales by Day of Week")
    axes[0].set_ylabel("Avg Sales")

    monthly_avg = df.groupby("month")["sales"].mean()
    axes[1].bar(monthly_avg.index, monthly_avg.values, color="#16a34a")
    axes[1].set_title("Average Sales by Month")
    axes[1].set_xlabel("Month")

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/seasonality.png", dpi=150)
    plt.close(fig)


def plot_forecast_comparison(predictions):
    fig, ax = plt.subplots(figsize=(12, 5))
    dates = pd.to_datetime(predictions["date"])
    ax.plot(dates, predictions["actual"], label="Actual", color="black", linewidth=2)
    ax.plot(dates, predictions["Linear Regression"], label="Linear Regression", linestyle="--")
    ax.plot(dates, predictions["Random Forest"], label="Random Forest", linestyle="--")
    ax.plot(dates, predictions["ARIMA"], label="ARIMA", linestyle="--")
    ax.set_title("Forecast vs. Actual Sales (Held-Out Test Period)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/forecast_comparison.png", dpi=150)
    plt.close(fig)


def plot_residuals(predictions, best_model="Linear Regression"):
    fig, ax = plt.subplots(figsize=(12, 4))
    dates = pd.to_datetime(predictions["date"])
    residuals = predictions["actual"] - predictions[best_model]
    ax.bar(dates, residuals, color="#dc2626", width=1.0)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(f"Residual Errors Over Time — {best_model}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Actual - Predicted")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/residuals.png", dpi=150)
    plt.close(fig)


def plot_metrics_comparison(metrics_df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    metrics = ["MAE", "RMSE", "MAPE (%)"]
    colors = ["#2563eb", "#16a34a", "#f59e0b"]
    for ax, metric, color in zip(axes, metrics, colors):
        ax.bar(metrics_df["Model"], metrics_df[metric], color=color)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Model Accuracy Comparison (lower is better)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/metrics_comparison.png", dpi=150)
    plt.close(fig)


def run_visualizations(
    processed_path="data/processed_sales_data.csv",
    predictions_path="outputs/metrics/predictions.csv",
    metrics_path="outputs/metrics/model_comparison.csv",
):
    df = pd.read_csv(processed_path, parse_dates=["date"])
    predictions = pd.read_csv(predictions_path)
    metrics_df = pd.read_csv(metrics_path)

    plot_historical_trend(df)
    plot_seasonality(df)
    plot_forecast_comparison(predictions)
    plot_residuals(predictions, best_model=metrics_df.iloc[0]["Model"])
    plot_metrics_comparison(metrics_df)

    print(f"5 charts saved to {FIG_DIR}/")


if __name__ == "__main__":
    run_visualizations()
