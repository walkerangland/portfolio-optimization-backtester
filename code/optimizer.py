import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def optimize_portfolio(returns, method):
    """Calculate long-only portfolio weights using historical returns."""

    if method not in ("equal_weight", "min_variance", "max_sharpe"):
        raise ValueError("Unknown optimization method")

    if returns.empty or len(returns) < 2:
        raise ValueError("Not enough historical returns")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns contain missing or invalid values")

    symbols = returns.columns
    n = len(symbols)

    initial_weights = np.ones(n) / n

    if method == "equal_weight" or n == 1:
        return pd.Series(initial_weights, index=symbols)

    mean_returns = returns.mean().to_numpy() * TRADING_DAYS
    covariance = returns.cov().to_numpy() * TRADING_DAYS

    def variance(weights):
        return weights @ covariance @ weights

    def variance_gradient(weights):
        return 2 * covariance @ weights

    def negative_sharpe(weights):
        expected_return = weights @ mean_returns
        volatility = np.sqrt(max(variance(weights), 1e-16))
        return -expected_return / volatility

    def sharpe_gradient(weights):
        expected_return = weights @ mean_returns
        volatility = np.sqrt(max(variance(weights), 1e-16))

        return (
            -mean_returns / volatility
            + expected_return * (covariance @ weights)
            / volatility**3
        )

    if method == "min_variance":
        objective = variance
        gradient = variance_gradient
    else:
        objective = negative_sharpe
        gradient = sharpe_gradient

    bounds = [(0.0, 1.0)] * n

    constraints = {
        "type": "eq",
        "fun": lambda weights: weights.sum() - 1.0,
        "jac": lambda weights: np.ones(n)
    }

    result = minimize(
        objective,
        initial_weights,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 500,
            "ftol": 1e-10
        }
    )

    if not result.success:
        raise RuntimeError(
            f"{method} optimization failed: {result.message}"
        )

    weights = np.clip(result.x, 0.0, 1.0)
    weights /= weights.sum()

    return pd.Series(weights, index=symbols)
