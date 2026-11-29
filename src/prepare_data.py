import pandas as pd
from pathlib import Path

# Input and output folders
DATA_DIR = Path("dataset/features")
TRAIN_DIR = Path("dataset/model_ready/train")
TEST_DIR = Path("dataset/model_ready/test")

TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

# Input features for machine learning
FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Daily_Return",
    "MA20",
    "MA50",
    "Volatility_20",
    "RSI_14",
    "Previous_Close",
    "Previous_Return"
]

# Updated prediction target
TARGET_COLUMN = "Target_Next_Return"

print("=" * 65)
print("STOCK MARKET TRAIN-TEST DATA PREPARATION")
print("NEXT-DAY RETURN PREDICTION")
print("=" * 65)

for ticker in tickers:

    print(f"\nPreparing {ticker}...")

    # Load feature-engineered dataset
    file_path = DATA_DIR / f"{ticker}_features.csv"
    df = pd.read_csv(file_path)

    # Convert date and sort chronologically
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Select required columns
    selected_columns = (
        ["Date"] + FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    df = df[selected_columns]

    # Chronological 80:20 split
    split_index = int(len(df) * 0.80)

    train_data = df.iloc[:split_index].copy()
    test_data = df.iloc[split_index:].copy()

    # Save training and testing datasets
    train_path = TRAIN_DIR / f"{ticker}_train.csv"
    test_path = TEST_DIR / f"{ticker}_test.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    print("Total records:", len(df))
    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))

    print(
        "Training date range:",
        train_data["Date"].min().date(),
        "to",
        train_data["Date"].max().date()
    )

    print(
        "Testing date range:",
        test_data["Date"].min().date(),
        "to",
        test_data["Date"].max().date()
    )

    print("Saved training file:", train_path)
    print("Saved testing file:", test_path)

print("\n" + "=" * 65)
print("TRAIN-TEST DATA PREPARATION COMPLETED!")
print("=" * 65)
