"""Visualize predictions_sample.csv produced by train.py.

Outputs (120 dpi PNG) into reports/figures:
- predicted_vs_actual.png : scatter (subsampled <= 5000) + y=x diagonal
- residuals_hist.png      : histogram of (prediction - fare_amount)
- fare_vs_distance.png    : binned mean fare_amount by trip_distance
"""
import argparse
import os
import sys

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DPI = 120


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot prediction diagnostics")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--figures", default="reports/figures")
    args = parser.parse_args()

    csv_path = os.path.join(args.reports, "predictions_sample.csv")
    if not os.path.exists(csv_path):
        print(f"[skip] {csv_path} not found; run train.py first")
        return 0

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"[skip] {csv_path} is empty")
        return 0

    os.makedirs(args.figures, exist_ok=True)

    required = {"fare_amount", "prediction", "trip_distance"}
    missing = required - set(df.columns)
    if missing:
        print(f"[error] {csv_path} missing columns: {sorted(missing)}")
        return 1

    # 1. Predicted vs actual scatter
    sub = df.sample(n=min(5000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(sub["fare_amount"], sub["prediction"], s=8, alpha=0.35)
    lo = float(min(sub["fare_amount"].min(), sub["prediction"].min()))
    hi = float(max(sub["fare_amount"].max(), sub["prediction"].max()))
    ax.plot([lo, hi], [lo, hi], color="red", linestyle="--", linewidth=1.5, label="y = x")
    ax.set_xlabel("Actual fare_amount")
    ax.set_ylabel("Predicted fare_amount")
    ax.set_title("Predicted vs actual fare_amount")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "predicted_vs_actual.png"), dpi=DPI)
    plt.close(fig)

    # 2. Residuals histogram
    residuals = df["prediction"] - df["fare_amount"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=60, color="#4c72b0", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Residual (prediction - actual)")
    ax.set_ylabel("Count")
    ax.set_title("Residual distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "residuals_hist.png"), dpi=DPI)
    plt.close(fig)

    # 3. Binned mean fare vs trip_distance (up to 99th percentile distance)
    upper = float(df["trip_distance"].quantile(0.99))
    upper = upper if upper > 0 else 1.0
    dist = df["trip_distance"].clip(lower=0, upper=upper)
    bins = pd.cut(dist, bins=30)
    grouped = df.groupby(bins, observed=True)["fare_amount"].mean()
    centers = [interval.mid for interval in grouped.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(centers, grouped.values, marker="o", linewidth=1.5)
    ax.set_xlabel("trip_distance (binned, midpoint)")
    ax.set_ylabel("Mean fare_amount")
    ax.set_title("Mean fare_amount vs trip_distance (binned)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "fare_vs_distance.png"), dpi=DPI)
    plt.close(fig)

    print(
        f"wrote figures to {args.figures}: predicted_vs_actual.png, "
        "residuals_hist.png, fare_vs_distance.png"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
