
# ==========================================================
# STOCK MARKET PREDICTIVE ANALYTICS
# PHASE 3: EXPLORATORY DATA ANALYSIS
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Define project folders

DATA_DIR = Path("dataset/cleaned")
OUTPUT_DIR = Path("outputs/eda")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Professional chart settings

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 120

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

stock_data = {}

print("=" * 60)
print("STOCK MARKET EXPLORATORY DATA ANALYSIS")
print("=" * 60)


# 2. Load all cleaned datasets

for ticker in tickers:

    file_path = DATA_DIR / f"{ticker}_cleaned.csv"

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    stock_data[ticker] = df

    print(f"{ticker}: {len(df)} records loaded")


# 3. Closing price trend for each company

for ticker, df in stock_data.items():

    plt.figure()

    plt.plot(
        df["Date"],
        df["Close"],
        label="Closing Price",
        linewidth=1.5
    )

    plt.title(f"{ticker} Historical Closing Price")
    plt.xlabel("Date")
    plt.ylabel("Stock Price (USD)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{ticker}_closing_price.png"
    )

    plt.close()


# 4. Trading volume analysis

for ticker, df in stock_data.items():

    plt.figure()

    plt.plot(
        df["Date"],
        df["Volume"],
        linewidth=1,
        label="Trading Volume"
    )

    plt.title(f"{ticker} Trading Volume Over Time")
    plt.xlabel("Date")
    plt.ylabel("Volume")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{ticker}_trading_volume.png"
    )

    plt.close()


# 5. Moving average analysis

for ticker, df in stock_data.items():

    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()

    plt.figure()

    plt.plot(
        df["Date"],
        df["Close"],
        label="Closing Price",
        alpha=0.6
    )

    plt.plot(
        df["Date"],
        df["MA20"],
        label="20-Day Moving Average"
    )

    plt.plot(
        df["Date"],
        df["MA50"],
        label="50-Day Moving Average"
    )

    plt.title(f"{ticker} Moving Average Analysis")
    plt.xlabel("Date")
    plt.ylabel("Stock Price (USD)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{ticker}_moving_average.png"
    )

    plt.close()

    stock_data[ticker] = df


# 6. Daily returns analysis

for ticker, df in stock_data.items():

    df["Daily_Return"] = df["Close"].pct_change() * 100

    plt.figure()

    sns.histplot(
        df["Daily_Return"].dropna(),
        bins=50,
        kde=True
    )

    plt.title(f"{ticker} Daily Returns Distribution")
    plt.xlabel("Daily Return (%)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{ticker}_daily_returns.png"
    )

    plt.close()


# 7. Correlation analysis

closing_prices = pd.DataFrame()

for ticker, df in stock_data.items():

    closing_prices[ticker] = df.set_index("Date")["Close"]

correlation_matrix = closing_prices.corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Stock Price Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stock_correlation_heatmap.png"
)

plt.close()


# 8. Statistical summary

summary = pd.DataFrame()

for ticker, df in stock_data.items():

    summary[ticker] = df[
        ["Open", "High", "Low", "Close", "Volume"]
    ].mean()

summary.to_csv(
    OUTPUT_DIR / "stock_statistical_summary.csv"
)


# 9. Final output

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY!")

print("\nCharts and reports saved in:")
print(OUTPUT_DIR)

print("\nGenerated visualizations:")
for file in OUTPUT_DIR.iterdir():
    print(file.name)

print("\n" + "=" * 60)
