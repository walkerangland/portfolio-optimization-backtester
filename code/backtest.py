import numpy as np
import pandas as pd

from optimizer import optimize_portfolio

START = "2023-01-01"
END = "2026-11-06"
TRADING_DAYS = 252


def build_targets(prices, method):
    """Calculate portfolio weights using only past data."""

    returns = prices.pct_change(fill_method=None)
    targets = {}

    dates = prices.loc[START:END].index

    for year in dates.year.unique():
        rebalance_date = dates[dates.year == year][0]

        if method == "spy":
            targets[rebalance_date] = pd.Series({"SPY": 1.0})
            continue

        historical = returns.loc[
            returns.index < rebalance_date
            ].drop(columns="SPY")

        historical = historical.iloc[1:]
        historical = historical.dropna(axis=1)

        if historical.empty or len(historical) < 252:
            raise ValueError("Insufficient historical data")

        weights = optimize_portfolio(historical, method)
        targets[rebalance_date] = weights

    return targets


def simulate(prices, targets, cost_bps=10):
    """Simulate portfolio returns, turnover and trading costs."""

    returns = prices.ffill().pct_change(fill_method=None)
    returns = returns.loc[START:END]

    weights = pd.Series(0.0, index=prices.columns)
    records = []

    for date, daily_returns in returns.iterrows():
        turnover = 0.0

        if date in targets:
            target = targets[date].reindex(
                weights.index, fill_value=0.0
            )

            turnover = (target - weights).abs().sum()
            weights = target.copy()

        cost = turnover * cost_bps / 10000

        daily_returns = daily_returns.fillna(0.0)

        gross_return = float(weights @ daily_returns)

        net_return = (
                (1 - cost) * (1 + gross_return) - 1
        )

        records.append({
            "Date": date,
            "Gross Return": gross_return,
            "Net Return": net_return,
            "Turnover": turnover,
            "Cost": cost
        })

        weights = (
                weights * (1 + daily_returns)
                / (1 + gross_return)
        )

    results = pd.DataFrame(records).set_index("Date")

    results["Gross Value"] = (
            1 + results["Gross Return"]
    ).cumprod()

    results["Net Value"] = (
            1 + results["Net Return"]
    ).cumprod()

    return results


def performance_metrics(returns):
    """Calculate portfolio performance statistics."""

    returns = returns.dropna()

    growth = (1 + returns).cumprod()

    cumulative_return = growth.iloc[-1] - 1

    volatility = returns.std(ddof=1) * np.sqrt(
        TRADING_DAYS
    )

    sharpe = (
        returns.mean() * TRADING_DAYS / volatility
        if volatility > 0 else np.nan
    )

    running_max = growth.cummax().clip(lower=1.0)
    drawdown = growth / running_max - 1

    return {
        "Cumulative Return": cumulative_return,
        "Annual Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min()
    }


def concentration_metrics(weights):
    """Measure how concentrated a portfolio is."""

    return {
        "Stocks Held": int((weights > 1e-6).sum()),
        "Largest Weight": weights.max(),
        "Top 10 Weight": weights.nlargest(10).sum(),
        "Effective Holdings": 1 / (weights ** 2).sum()
    }
