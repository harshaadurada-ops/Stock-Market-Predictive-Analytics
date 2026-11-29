
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PREDICTION_DIR = Path("outputs/predictions_return")
OUTPUT_DIR = Path("outputs/prediction_charts")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

plt.style.use("ggplot")

print("=" * 65)
print("ACTUAL VS PREDICTED STOCK PRICE VISUALIZATION")
print("=" * 65)

for ticker in tickers:

    print(f"\nGenerating chart for {ticker}...")

    file_path = PREDICTION_DIR / f"{ticker}_predictions.csv"
    df = pd.read_csv(file_path)

    df["Date"] = pd.to_datetime(df["Date"])

    plt.figure(figsize=(14, 7))

    plt.plot(
        df["Date"],
        df["Actual_Close"],
        label="Actual Closing Price",
        linewidth=2
    )

    plt.plot(
        df["Date"],
        df["Predicted_Close"],
        label="Random Forest Prediction",
        linewidth=1.5,
        linestyle="--"
    )

    plt.plot(
        df["Date"],
        df["Baseline_Close"],
        label="Baseline Prediction",
        linewidth=1.2,
        alpha=0.7
    )

    plt.title(
        f"{ticker} - Actual vs Predicted Closing Price",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Date")
    plt.ylabel("Stock Price (USD)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{ticker}_prediction_chart.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Chart saved:", output_path)

print("\n" + "=" * 65)
print("ALL PREDICTION CHARTS GENERATED SUCCESSFULLY!")
print("=" * 65)
