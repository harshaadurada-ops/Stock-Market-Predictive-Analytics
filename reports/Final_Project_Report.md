FINAL PROJECT REPORT

Predictive Analytics for Stock Market Movements

Project Domain: Data Analytics and Machine Learning
Programming Language: Python
Machine Learning Algorithm: Random Forest Regressor
Prediction Objective: Next-day percentage stock return

1. Abstract

Stock market analysis involves studying historical market data to understand price movements and market trends. This project, titled "Predictive Analytics for Stock Market Movements", develops a machine learning workflow to analyze historical stock data and predict next-day stock returns.

The project analyzes five major technology companies: Apple, Microsoft, Alphabet, Amazon, and NVIDIA. Historical stock market data is collected using Yahoo Finance through the Python yfinance library.

The collected data is cleaned, explored, and transformed using technical indicators such as moving averages, daily returns, volatility, and Relative Strength Index (RSI). Separate Random Forest Regression models are trained for each company.

Model performance is evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared. Predictions are also compared with a zero-return baseline.

The experiment demonstrates an end-to-end financial data analytics workflow and highlights the challenges of short-term stock market prediction.

2. Introduction

Stock markets are influenced by several factors, including company performance, economic conditions, investor sentiment, and global events.

Analyzing historical stock data can help identify trends and understand market behavior. Machine learning techniques provide methods for exploring relationships in financial data and generating predictions.

This project applies Python-based data analytics and machine learning techniques to historical stock market information.

3. Problem Statement

Stock prices fluctuate frequently, making short-term market movements difficult to predict.

The objective of this project is to develop machine learning models that analyze historical stock information and predict the next trading day's percentage return for selected companies.

The project also evaluates whether the models perform better than a simple zero-return baseline.

4. Project Objectives

Collect historical stock market data.

Clean and preprocess financial datasets.

Perform exploratory data analysis.

Calculate technical indicators.

Prepare chronological training and testing datasets.

Train Random Forest regression models.

Evaluate model performance.

Compare predictions with a baseline.

Visualize stock price trends and predictions.

Identify limitations and possible improvements.

5. Dataset Description

Historical daily stock market data was obtained from Yahoo Finance using yfinance.

The project analyzes the following companies:

Company

Ticker

Apple

AAPL

Microsoft

MSFT

Alphabet

GOOGL

Amazon

AMZN

NVIDIA

NVDA

Dataset details:

Historical period: Approximately five years

Frequency: Daily

Records per stock: 1,255

Total raw records: 6,275

The original dataset contains Date, Open, High, Low, Close, Adjusted Close, and Volume columns.

6. Tools and Technologies

Technology

Purpose

Python

Programming

Pandas

Data manipulation

NumPy

Numerical operations

Matplotlib

Data visualization

Seaborn

Statistical visualization

Scikit-learn

Machine learning

yfinance

Historical stock data collection

Joblib

Saving trained models

VS Code

Development environment

7. Methodology

The project follows these stages:

7.1 Data Collection

Historical stock market data was downloaded for five companies using yfinance.

Each company initially contained 1,255 daily records.

7.2 Data Cleaning

The datasets were checked for:

Missing values

Duplicate records

Correct date formatting

Chronological ordering

The five datasets contained no missing values or duplicate records in the cleaning checks.

7.3 Exploratory Data Analysis

EDA was performed to understand stock price behavior and market trends.

The following visualizations were generated:

Closing price trends

Daily percentage returns

Moving averages

Trading volume

Stock correlation heatmap

Statistical summary

7.4 Feature Engineering

Technical indicators and historical features were calculated.

Feature

Description

Open

Opening price

High

Highest price

Low

Lowest price

Close

Closing price

Volume

Trading volume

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

A total of 12 input features were used.

Prediction Target: Next-day percentage return.

The target was calculated as:

Next-Day Return (%) = ((Next-Day Close / Current Close) - 1) × 100

After feature engineering, each stock contained 1,205 usable records.

7.5 Training and Testing

The data was divided chronologically:

Training: 80% (964 records per stock)

Testing: 20% (241 records per stock)

A chronological split was used to preserve the time order of financial observations.

7.6 Model Development

Random Forest Regressor was selected for next-day percentage return prediction.

Separate models were trained for each of the five stocks.

The model used historical prices, trading volume, returns, moving averages, volatility, and RSI features.

Predictions were converted into estimated closing prices for comparison and visualization.

The predictions assume that the current trading day's market data is available after market close.

7.7 Feature Scaling

Feature scaling was not applied because Random Forest is a tree-based algorithm and does not require standardization of input features.

8. Model Evaluation

The models were evaluated using:

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

R-squared (R2)

8.1 Return Prediction Results

Stock

MAE (%)

RMSE (%)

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

8.2 Baseline Comparison

A zero-return baseline was used. It assumes that the next trading day's closing price remains equal to the current trading day's closing price.

Stock

Model Price MAE ($)

Baseline MAE ($)

Model Price RMSE ($)

Baseline RMSE ($)

AAPL

3.4647

3.4533

4.8073

4.7838

MSFT

6.8180

6.5773

9.6555

9.4502

GOOGL

5.3854

4.9406

7.5854

7.1212

AMZN

4.2689

3.9100

5.7394

5.3683

NVDA

4.2890

4.0903

5.8369

5.7314

The Random Forest models did not outperform the zero-return baseline on price MAE or RMSE for any of the five stocks.

This is an important experimental result. It indicates that the selected features and model configuration were insufficient to improve short-term prediction accuracy over the simple baseline.

9. Results and Discussion

The project successfully completed the data analytics and machine learning workflow.

The analysis generated historical stock charts, technical indicator visualizations, prediction charts, trained model files, and model evaluation results.

The evaluation showed that short-term stock return prediction remains challenging. Four models had negative R-squared values, while NVIDIA's model had a small positive R-squared value.

However, none of the models achieved better price MAE or RMSE than the zero-return baseline.

The results demonstrate why baseline comparison is important when evaluating predictive models.

10. Limitations

The project uses historical market data only.

News and investor sentiment are not included.

Economic events and external market conditions are not modeled.

The Random Forest models did not outperform the baseline.

Short-term stock returns contain substantial uncertainty.

The experiment uses a single chronological train/test split.

The project is an educational experiment and not a financial forecasting service.

11. Future Scope

Future improvements may include:

Classification of upward and downward price movements.

Testing Logistic Regression and other algorithms.

Comparing Random Forest with gradient boosting models.

Exploring LSTM-based time-series models.

Adding financial news sentiment.

Including broader market and economic indicators.

Testing different feature sets and validation strategies.

12. Conclusion

The project successfully demonstrates an end-to-end stock market data analytics workflow using Python and machine learning.

It includes data collection, cleaning, exploratory analysis, feature engineering, model development, evaluation, and visualization.

Although the Random Forest models did not outperform the zero-return baseline, the experiment provides useful insights into the difficulty of predicting short-term stock market movements.

The project also demonstrates the importance of rigorous evaluation, baseline comparison, and honest interpretation of machine learning results.

13. Disclaimer

This project is developed for academic and educational purposes only. The predictions and analysis should not be considered financial advice or investment recommendations.