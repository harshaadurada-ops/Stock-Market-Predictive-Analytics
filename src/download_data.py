
import yfinance as yf
import pandas as pd
from pathlib import Path

# Create dataset folder
DATA_DIR = Path("dataset")
DATA_DIR.mkdir(exist_ok=True)

# Five companies for stock market analysis
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

print("=" * 50)
print("STOCK MARKET PREDICTIVE ANALYTICS")
print("HISTORICAL DATA COLLECTION")
print("=" * 50)

for ticker in tickers:

    print(f"\nDownloading data for {ticker}...")

    try:
        # Download five years of historical stock data
        stock = yf.download(
            ticker,
            period="5y",
            interval="1d",
            auto_adjust=False,
            progress=False
        )

        if stock.empty:
            print(f"No data available for {ticker}")
            continue

        # Convert multi-level columns into normal columns
        if isinstance(stock.columns, pd.MultiIndex):
            stock.columns = stock.columns.get_level_values(0)

        # Convert date index into a normal column
        stock.reset_index(inplace=True)

        # Save data as CSV
        file_path = DATA_DIR / f"{ticker}.csv"
        stock.to_csv(file_path, index=False)

        print(f"SUCCESS: {ticker} downloaded")
        print(f"Total records: {len(stock)}")
        print(f"Saved location: {file_path}")

    except Exception as error:
        print(f"FAILED: {ticker}")
        print(f"Error: {error}")

print("\n" + "=" * 50)
print("DATA COLLECTION PROCESS FINISHED")
print("=" * 50)
