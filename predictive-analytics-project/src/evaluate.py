"""
evaluate.py
-----------
Computes standard forecasting accuracy metrics for each model:
  - MAE  (Mean Absolute Error)          -> average error in original units
  - RMSE (Root Mean Squared Error)      -> penalizes large errors more
  - MAPE (Mean Absolute Percentage Err) -> scale-independent, easy to explain
  - R^2  (Coefficient of Determination) -> variance explained
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_COLS = ["Linear Regression", "Random Forest", "ARIMA"]


def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def evaluate_models(predictions_path="outputs/metrics/predictions.csv"):
    df = pd.read_csv(predictions_path)
    actual = df["actual"]

    rows = []
    for model in MODEL_COLS:
        preds = df[model]
        rows.append({
            "Model": model,
            "MAE": mean_absolute_error(actual, preds),
            "RMSE": np.sqrt(mean_squared_error(actual, preds)),
            "MAPE (%)": mean_absolute_percentage_error(actual, preds),
            "R2": r2_score(actual, preds),
        })

    metrics_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    metrics_df.to_csv("outputs/metrics/model_comparison.csv", index=False)

    print("\nModel Accuracy Comparison (sorted by RMSE, best first)\n")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nBest model: {metrics_df.iloc[0]['Model']}")
    print("Saved -> outputs/metrics/model_comparison.csv")

    return metrics_df


if __name__ == "__main__":
    evaluate_models()
