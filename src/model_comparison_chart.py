
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# File locations
EVALUATION_FILE = Path("outputs/model_evaluation_return/model_comparison.csv")
OUTPUT_DIR = Path("outputs/model_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model evaluation results
df = pd.read_csv(EVALUATION_FILE)

print("=" * 65)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 65)

print("\nEvaluation data:")
print(df.to_string(index=False))

# Check expected columns
print("\nAvailable columns:")
print(df.columns.tolist())

# Plot MAE comparison
if {"Ticker", "Price_MAE", "Baseline_MAE"}.issubset(df.columns):

    x = range(len(df))
    width = 0.35

    plt.figure(figsize=(12, 7))

    plt.bar(
        [i - width / 2 for i in x],
        df["Price_MAE"],
        width,
        label="Random Forest MAE"
    )

    plt.bar(
        [i + width / 2 for i in x],
        df["Baseline_MAE"],
        width,
        label="Baseline MAE"
    )

    plt.xlabel("Stock Ticker")
    plt.ylabel("Mean Absolute Error (USD)")
    plt.title("Random Forest vs Baseline - Price MAE Comparison")
    plt.xticks(list(x), df["Ticker"])
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "mae_comparison.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print("\nMAE comparison chart saved:", output_path)

else:
    print("\nExpected columns were not found.")
    print("Please share the evaluation CSV column names.")

print("\n" + "=" * 65)
print("MODEL COMPARISON VISUALIZATION COMPLETED!")
print("=" * 65)
