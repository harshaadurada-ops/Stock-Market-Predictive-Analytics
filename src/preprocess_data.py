import pandas as pd
from pathlib import Path

# 1. Define dataset folders
DATA_DIR = Path("dataset")
CLEAN_DIR = DATA_DIR / "cleaned"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# 2. Define stock companies
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

print("=" * 60)
print("STOCK MARKET DATA CLEANING AND PREPROCESSING")
print("=" * 60)

# 3. Process each company dataset
for ticker in tickers:

    print(f"\nProcessing: {ticker}")

    # Load original CSV
    file_path = DATA_DIR / f"{ticker}.csv"
    df = pd.read_csv(file_path)

    print("Original shape:", df.shape)

    # Convert date column
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort records chronologically
    df = df.sort_values(by="Date")

    # Check missing values
    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Check and remove duplicate records
    duplicates = df.duplicated().sum()
    print("\nDuplicate records:", duplicates)

    df = df.drop_duplicates()

    # Fill missing numerical values using previous values
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    df[numeric_columns] = df[numeric_columns].ffill()

    # Remove any remaining missing values
    df = df.dropna()

    # Verify cleaned dataset
    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nCleaned shape:", df.shape)

    # Save cleaned dataset
    output_path = CLEAN_DIR / f"{ticker}_cleaned.csv"
    df.to_csv(output_path, index=False)

    print("\nSaved:", output_path)

print("\n" + "=" * 60)
print("ALL DATASETS CLEANED SUCCESSFULLY")
print("=" * 60)
