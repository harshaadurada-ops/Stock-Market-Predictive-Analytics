
import pandas as pd
import numpy as np
from pathlib import Path

# Project folders
DATA_DIR = Path("dataset/cleaned")
OUTPUT_DIR = Path("dataset/features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Companies
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

print("=" * 65)
print("STOCK MARKET FEATURE ENGINEERING")
print("NEXT-DAY RETURN PREDICTION")
print("=" * 65)

for ticker in tickers:

    print(f"\nProcessing {ticker}...")

    # Load cleaned data
    file_path = DATA_DIR / f"{ticker}_cleaned.csv"
    df = pd.read_csv(file_path)

    # Convert Date and sort records
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # 1. Daily percentage return
    df["Daily_Return"] = df["Close"].pct_change() * 100

    # 2. Moving averages
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()

    # 3. Daily return volatility
    df["Volatility_20"] = (
        df["Daily_Return"].rolling(window=20).std()
    )

    # 4. RSI (Relative Strength Index)
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI_14"] = 100 - (100 / (1 + rs))

    # Handle periods with no losses
    df.loc[
        (avg_loss == 0) & (avg_gain > 0), "RSI_14"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0), "RSI_14"
    ] = 50

    # 5. Previous-day features
    df["Previous_Close"] = df["Close"].shift(1)
    df["Previous_Return"] = df["Daily_Return"].shift(1)

    # 6. New prediction target:
    # Next trading day's percentage return
    df["Target_Next_Return"] = (
        (df["Close"].shift(-1) / df["Close"]) - 1
    ) * 100

    # Remove rows with missing feature or target values
    df = df.dropna().reset_index(drop=True)

    # Save engineered dataset
    output_path = OUTPUT_DIR / f"{ticker}_features.csv"
    df.to_csv(output_path, index=False)

    print("Records after feature engineering:", len(df))
    print("Features created successfully")
    print("Saved:", output_path)

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nTarget return statistics:")
    print(df["Target_Next_Return"].describe().round(4))

print("\n" + "=" * 65)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
print("=" * 65)
