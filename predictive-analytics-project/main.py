"""
main.py
-------
Runs the full predictive analytics pipeline end-to-end:
  1. Generate (or load) historical data
  2. Clean & preprocess it
  3. Train forecasting models
  4. Evaluate accuracy
  5. Generate visualizations

Usage:
    python main.py
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data.generate_data import generate_sales_data
from src.preprocess import run_preprocessing
from src.train_models import run_training
from src.evaluate import evaluate_models
from src.visualize import run_visualizations


def main():
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/metrics", exist_ok=True)

    print("=" * 60)
    print("STEP 1/5: Generating historical dataset")
    print("=" * 60)
    df = generate_sales_data()
    df.to_csv("data/raw_sales_data.csv", index=False)
    print(f"Saved {len(df)} rows -> data/raw_sales_data.csv\n")

    print("=" * 60)
    print("STEP 2/5: Cleaning & preprocessing")
    print("=" * 60)
    run_preprocessing()
    print()

    print("=" * 60)
    print("STEP 3/5: Training models")
    print("=" * 60)
    run_training()
    print()

    print("=" * 60)
    print("STEP 4/5: Evaluating accuracy")
    print("=" * 60)
    evaluate_models()
    print()

    print("=" * 60)
    print("STEP 5/5: Generating visualizations")
    print("=" * 60)
    run_visualizations()
    print()

    print("Pipeline complete. See outputs/figures/ and outputs/metrics/")


if __name__ == "__main__":
    main()
