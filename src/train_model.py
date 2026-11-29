
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Project directories
TRAIN_DIR = Path("dataset/model_ready/train")
TEST_DIR = Path("dataset/model_ready/test")

MODEL_DIR = Path("outputs/models_return")
PREDICTION_DIR = Path("outputs/predictions_return")
REPORT_DIR = Path("outputs/model_evaluation_return")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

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

TARGET_COLUMN = "Target_Next_Return"

results = []

print("=" * 70)
print("RANDOM FOREST NEXT-DAY STOCK RETURN PREDICTION")
print("=" * 70)

for ticker in tickers:

    print(f"\nTraining model for {ticker}...")

    # Load training and testing data
    train_df = pd.read_csv(TRAIN_DIR / f"{ticker}_train.csv")
    test_df = pd.read_csv(TEST_DIR / f"{ticker}_test.csv")

    # Prepare features and target returns
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    # Create Random Forest model
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict next-day percentage returns
    predicted_returns = model.predict(X_test)

    # Convert predicted returns into estimated closing prices
    predicted_prices = (
        X_test["Close"].to_numpy()
        * (1 + predicted_returns / 100)
    )

    # Actual next-day closing prices
    actual_prices = (
        X_test["Close"].to_numpy()
        * (1 + y_test.to_numpy() / 100)
    )

    # Baseline: assume next-day return is zero
    baseline_prices = X_test["Close"].to_numpy()

    # Evaluate percentage return predictions
    return_mae = mean_absolute_error(
        y_test, predicted_returns
    )

    return_rmse = np.sqrt(
        mean_squared_error(y_test, predicted_returns)
    )

    return_r2 = r2_score(y_test, predicted_returns)

    # Evaluate estimated closing prices
    price_mae = mean_absolute_error(
        actual_prices, predicted_prices
    )

    price_rmse = np.sqrt(
        mean_squared_error(actual_prices, predicted_prices)
    )

    baseline_mae = mean_absolute_error(
        actual_prices, baseline_prices
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual_prices, baseline_prices)
    )

    # Save trained model
    model_path = MODEL_DIR / f"{ticker}_return_model.joblib"
    joblib.dump(model, model_path)

    # Save predictions
    prediction_df = pd.DataFrame({
        "Date": test_df["Date"],
        "Actual_Return": y_test,
        "Predicted_Return": predicted_returns,
        "Actual_Close": actual_prices,
        "Predicted_Close": predicted_prices,
        "Baseline_Close": baseline_prices
    })

    prediction_path = (
        PREDICTION_DIR / f"{ticker}_predictions.csv"
    )

    prediction_df.to_csv(prediction_path, index=False)

    # Save feature importance
    importance_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / f"{ticker}_feature_importance.csv",
        index=False
    )

    # Store evaluation metrics
    results.append({
        "Ticker": ticker,
        "Return_MAE": return_mae,
        "Return_RMSE": return_rmse,
        "Return_R2": return_r2,
        "Price_MAE": price_mae,
        "Price_RMSE": price_rmse,
        "Baseline_MAE": baseline_mae,
        "Baseline_RMSE": baseline_rmse
    })

    print(f"\n{ticker} MODEL RESULTS")
    print("-" * 45)
    print(f"Return MAE:      {return_mae:.4f}%")
    print(f"Return RMSE:     {return_rmse:.4f}%")
    print(f"Return R2:       {return_r2:.4f}")
    print(f"Price MAE:       ${price_mae:.4f}")
    print(f"Price RMSE:      ${price_rmse:.4f}")
    print(f"Baseline MAE:    ${baseline_mae:.4f}")
    print(f"Baseline RMSE:   ${baseline_rmse:.4f}")
    print("Model saved:", model_path)

# Save final comparison report
results_df = pd.DataFrame(results)

results_path = REPORT_DIR / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 70)
print("FINAL RETURN MODEL COMPARISON")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

print("\nEvaluation report saved:", results_path)

print("\nALL FIVE RETURN MODELS TRAINED SUCCESSFULLY!")
print("=" * 70)
