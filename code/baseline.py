
from pathlib import Path
import numpy as np
import pandas as pd

PRICE_DIR = Path("data/prices")
START = "2019-01-02"
END = "2026-11-06"


def load_prices():
    if not PRICE_DIR.is_dir():
        raise FileNotFoundError(
            "Run this from the project root; data/prices was not found"
        )

    series = {}

    for file in sorted(PRICE_DIR.glob("*.csv")):
        df = pd.read_csv(file, usecols=["Date", "Close"])
        df["Date"] = pd.to_datetime(df["Date"])
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

        s = df.dropna(subset=["Date"]).drop_duplicates(
            "Date", keep="last"
        )
        series[file.stem] = s.set_index("Date")["Close"]

    if "SPY" not in series:
        raise FileNotFoundError("Missing data/prices/SPY.csv")

    prices = pd.concat(series, axis=1).sort_index().loc[START:END]
    return prices


def metrics(returns):
    returns = returns.dropna()

    if len(returns) < 2:
        return "Not enough data"

    cumulative = (1 + returns).prod() - 1
    volatility = returns.std(ddof=1) * np.sqrt(252)

    sharpe = (
        returns.mean() / returns.std(ddof=1) * np.sqrt(252)
        if returns.std(ddof=1) > 0
        else float("nan")
    )

    return (
        f"days={len(returns)}, "
        f"cumulative_return={cumulative:.2%}, "
        f"annual_volatility={volatility:.2%}, "
        f"Sharpe_0rf={sharpe:.3f}"
    )


def main():
    prices = load_prices()
    stocks = prices.drop(columns="SPY")

    returns = prices.pct_change(fill_method=None)

    equal_weight = returns.drop(columns="SPY").mean(
        axis=1, skipna=True
    )

    comparison = pd.DataFrame({
        "Equal weight": equal_weight,
        "SPY": returns["SPY"]
    }).dropna()

    print(f"Files loaded: {len(prices.columns)}")
    print(f"Stocks: {stocks.shape[1]}")
    print("Benchmark: SPY")
    print(
        f"Price dates: {prices.index.min().date()} "
        f"through {prices.index.max().date()}"
    )
    print(f"Trading dates: {len(prices)}")
    print(
        f"Total price observations: "
        f"{int(prices.notna().sum().sum()):,}"
    )

    print("\nFirst five AAPL rows:")
    if "AAPL" in prices:
        print(prices["AAPL"].dropna().head().to_string())

    print("\nEQUAL WEIGHT BASELINE")
    print("Daily rebalanced, before transaction costs")
    print("Sharpe ratio assumes zero risk-free rate")

    periods = [
        ("Training: 2019-2022", "2019-01-02", "2022-12-30"),
        ("Validation: 2023-2024", "2023-01-01", "2024-12-31"),
        ("Testing: 2025-2026", "2025-01-01", "2026-11-06"),
    ]

    for label, start, end in periods:
        subset = comparison.loc[start:end]

        print(f"\n{label}")
        print("Equal weight:", metrics(subset["Equal weight"]))
        print("SPY:         ", metrics(subset["SPY"]))

    print("\nBaseline complete.")
    print("Note: this is not the optimized portfolio.")
    print(
        "Historical comparisons may have survivorship bias "
        "because the ticker list uses current constituents."
    )


if __name__ == "__main__":
    main()
