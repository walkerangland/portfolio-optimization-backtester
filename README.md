# Portfolio Optimization Backtester

A Python framework for evaluating whether portfolios optimized
using historical stock returns outperform simpler investment
strategies on unseen market data.

## Features

- Analysis of 503 S&P 500 stocks and SPY
- Processing of 974,173 historical price observations
- Constrained numerical portfolio optimization
- Chronological walk-forward backtesting
- Annual portfolio rebalancing
- Transaction cost modeling
- Portfolio concentration and risk analysis
- Eight automated correctness tests

## Technologies

Python, NumPy, pandas, SciPy, Matplotlib, pytest, yfinance

## Strategies

- Equal Weight
- Minimum Variance
- Maximum Sharpe Ratio
- SPY Benchmark

## Results

Final out-of-sample testing: January 2025 to November 2026,
after transaction costs.

| Strategy | Return | Sharpe Ratio | Max Drawdown |
|---|---:|---:|---:|
| Equal Weight | 32.11% | 1.074 | -16.38% |
| Minimum Variance | 32.23% | 1.213 | -9.36% |
| Maximum Sharpe | 36.84% | 1.057 | -17.34% |
| SPY | 27.92% | 0.867 | -18.76% |

Maximum Sharpe achieved the highest cumulative return,
while Minimum Variance achieved the strongest risk-adjusted
performance.

## Visualizations

### Portfolio Growth

![Portfolio Growth](images/portfolio_growth.png)

### Sharpe Ratio Comparison

![Sharpe Comparison](images/sharpe_co![Sharpe Comparison](images/sharpe_co![Sh](images/drawdowns.png)

### Transaction Costs

![Transaction Costs](images/transaction_costs.png)

## Installation

Python 3.12 is recommended.

    python -m pip install -r requirements.txt

## Running the Project

Run all commands from the repository root.

Download historical price data:

    python code/download_prices.py

Run the baseline:

    python code/baseline.py

Run the complete backtest:

    python code/main.py

Run the automated tests:

    PYTHONPATH=code python -m pytest code/tests -q

Historical price files are excluded from this repository.
Downloading the data again may produce slightly different
results due to historical data revisions.

## Project Structure

- code/baseline.py: Data loading and baseline analysis
- code/optimizer.py: Portfolio optimization
- code/backtest.py: Portfolio simulation
- code/main.py: Experiment execution
- code/download_prices.py: Historical data collection
- code/get_tickers.py: S&P 500 constituent collection
- code/tests/: Automated correctness tests
- images/: Generated visualizations
- output/: Performance summary

## Limitations

The analysis uses current S&P 500 constituents, introducing
survivorship bias. Other limitations include historical
estimation error, idealized trade execution, and a limited
out-of-sample testing period.

## Author

Walker Angland

University of Georgia - Computer Science

Originally developed as an individual Computational Investing
final project in Fall 2026, with AI-assistfinal project in Fall 2026, with AI-assistfn.

Private repository. Academic work is not authorized for
public distribution without instructor permission.
