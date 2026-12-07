import numpy as np
import pandas as pd

from optimizer import optimize_portfolio
from backtest import (
    simulate,
    performance_metrics,
    concentration_metrics,
    build_targets
)


def sample_returns():
    return pd.DataFrame({
        "A": [0.02, 0.00, 0.02, 0.00],
        "B": [0.03, 0.03, -0.01, -0.01]
    })


def test_equal_weight():
    weights = optimize_portfolio(
        sample_returns(), "equal_weight"
    )

    assert np.allclose(weights, [0.5, 0.5])


def test_minimum_variance():
    weights = optimize_portfolio(
        sample_returns(), "min_variance"
    )

    assert np.allclose(weights, [0.8, 0.2], atol=1e-4)


def test_maximum_sharpe():
    weights = optimize_portfolio(
        sample_returns(), "max_sharpe"
    )

    assert np.allclose(weights, [0.8, 0.2], atol=1e-4)


def test_portfolio_constraints():
    for method in [
        "equal_weight",
        "min_variance",
        "max_sharpe"
    ]:
        weights = optimize_portfolio(
            sample_returns(), method
        )

        assert np.isclose(weights.sum(), 1.0)
        assert (weights >= 0).all()
        assert (weights <= 1).all()


def test_transaction_costs():
    prices = pd.DataFrame(
        {"A": [100, 110, 121]},
        index=pd.to_datetime([
            "2022-12-30",
            "2023-01-03",
            "2023-01-04"
        ])
    )

    targets = {
        pd.Timestamp("2023-01-03"):
            pd.Series({"A": 1.0})
    }

    results = simulate(prices, targets, cost_bps=10)

    assert np.isclose(
        results["Gross Value"].iloc[-1], 1.21
    )

    assert np.isclose(
        results["Net Value"].iloc[-1], 1.20879
    )

    assert np.isclose(results["Turnover"].sum(), 1.0)


def test_performance_metrics():
    returns = pd.Series([0.10, -0.10])

    results = performance_metrics(returns)

    assert np.isclose(
        results["Cumulative Return"], -0.01
    )

    assert np.isclose(
        results["Maximum Drawdown"], -0.10
    )


def test_concentration():
    weights = pd.Series([0.5, 0.5])

    results = concentration_metrics(weights)

    assert results["Stocks Held"] == 2
    assert np.isclose(results["Effective Holdings"], 2)
    assert np.isclose(results["Largest Weight"], 0.5)


def test_no_lookahead():
    dates = pd.bdate_range(
        end="2023-01-04", periods=270
    )

    t = np.arange(len(dates))

    prices = pd.DataFrame({
        "A": 100 * np.exp(0.001 * t + 0.02 * np.sin(t)),
        "B": 100 * np.exp(0.002 * t + 0.01 * np.cos(t)),
        "SPY": 100 + t
    }, index=dates)

    changed = prices.copy()
    changed.loc["2023-01-01":, "A"] *= 2

    for method in [
        "equal_weight",
        "min_variance",
        "max_sharpe"
    ]:
        original = build_targets(prices, method)
        modified = build_targets(changed, method)

        date = next(iter(original))

        assert np.allclose(
            original[date], modified[date]
        )
