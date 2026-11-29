Predictive Analytics for Stock Market Movements

Project Overview

An end-to-end Data Analytics and Machine Learning project that analyzes historical stock market data and predicts next-day stock returns for five major technology companies.

The project covers data collection, preprocessing, exploratory data analysis, technical indicator engineering, Random Forest regression, model evaluation, and visualization.

Project Type: Data Analytics & Machine Learning Major Project

Objectives

Collect historical stock market data.

Clean and preprocess financial datasets.

Perform exploratory data analysis (EDA).

Calculate technical indicators.

Build machine learning models to predict next-day stock returns.

Evaluate model performance using statistical metrics.

Compare predictions against a zero-return baseline.

Visualize actual and predicted stock prices.

Stocks Analyzed

Company

Ticker

Apple

AAPL

Microsoft

MSFT

Alphabet (Google)

GOOGL

Amazon

AMZN

NVIDIA

NVDA

Technologies Used

Python

Pandas and NumPy

Matplotlib and Seaborn

Scikit-learn

yfinance

Joblib

Dataset

Historical daily stock market data was collected from Yahoo Finance using the yfinance library.

Historical period: Approximately five years

Frequency: Daily

Companies: Five

Raw records: 1,255 per stock

Total raw records: 6,275

Dataset columns include Date, Open, High, Low, Close, Adjusted Close, and Volume.

Project Workflow

Data Collection

Data Cleaning and Preprocessing

Exploratory Data Analysis

Feature Engineering

Training and Testing Data Preparation

Random Forest Model Training

Model Evaluation and Baseline Comparison

Prediction Visualization

Feature Engineering

Feature

Description

Daily_Return

Daily percentage return

MA20

20-day moving average

MA50

50-day moving average

Volatility_20

20-day rolling return volatility

RSI_14

14-day Relative Strength Index

Previous_Close

Previous trading day's closing price

Previous_Return

Previous trading day's return

Prediction Target: Next-day percentage return.

Machine Learning Model

A Random Forest Regressor was trained separately for each stock.

Data split:

Training: 80% (964 records per stock)

Testing: 20% (241 records per stock)

Method: Chronological split to preserve time order.

Evaluation metrics:

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

R-squared (R2)

A zero-return baseline was used for comparison. It assumes that the next trading day's closing price will equal the current day's closing price.

Model Evaluation Results

Next-Day Return Prediction

Stock

Return MAE (%)

Return RMSE (%)

R-squared

AAPL

1.1611

1.6040

-0.0134

MSFT

1.5506

2.2294

-0.0616

GOOGL

1.6245

2.2850

-0.1418

AMZN

1.7603

2.3718

-0.1435

NVDA

2.2194

3.3152

0.0162

Important Finding

The Random Forest models did not outperform the zero-return baseline on price MAE or RMSE for any of the five stocks.

This demonstrates that short-term stock market movements are difficult to predict using historical prices and technical indicators alone.

The results are reported honestly rather than claiming an improvement that the experiment did not achieve.

Visualizations

The project generates:

Historical closing price charts

Daily return charts

Moving average charts

Trading volume charts

Stock correlation heatmap

Actual vs. predicted stock price charts

Model performance comparison chart

How to Run the Project

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL
cd Stock-Market-Predictive-Analytics

2. Create a virtual environment

python -m venv .venv

3. Activate the environment (Windows PowerShell)

.\.venv\Scripts\Activate.ps1

4. Install dependencies

python -m pip install -r requirements.txt

5. Run the project scripts in order

python src/download_data.py
python src/preprocess_data.py
python src/eda_analysis.py
python src/feature_engineering.py
python src/prepare_data.py
python src/train_model.py
python src/visualize_predictions.py

Run commands from the project root directory.

Limitations

Stock prices are influenced by unpredictable market events.

The model uses historical market data and technical indicators only.

News, economic events, and market sentiment are not included.

The Random Forest model did not outperform the baseline in this experiment.

Tree-based models do not require feature scaling, so scaling was not applied.

Predictions are made using current-day market data, assuming it is available after market close.

Results should not be considered financial advice.

Future Improvements

Experiment with classification models for predicting upward and downward price movements.

Compare Random Forest with Linear Regression and other suitable algorithms.

Explore LSTM and other time-series approaches.

Include market sentiment and economic indicators.

Improve feature engineering and hyperparameter tuning.

Conclusion

This project demonstrates an end-to-end stock market analytics workflow, from historical data collection and preprocessing to feature engineering, machine learning, evaluation, and visualization.

The experiment highlights the importance of comparing machine learning models against simple baselines and documenting limitations honestly.

Disclaimer: This project is for educational and analytical purposes only. It does not provide investment recommendations.