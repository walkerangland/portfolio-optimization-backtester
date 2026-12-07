from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from baseline import load_prices
from backtest import (
    build_targets,
    simulate,
    performance_metrics,
    concentration_metrics
)

OUTPUT_DIR = Path("output")
IMAGE_DIR = Path("images")

COST_BPS = 10

METHODS = {
    "equal_weight": "Equal Weight",
    "min_variance": "Minimum Variance",
    "max_sharpe": "Maximum Sharpe",
    "spy": "SPY"
}

PERIODS = {
    "Validation 2023": ("2023-01-01", "2023-12-31"),
    "Validation 2024": ("2024-01-01", "2024-12-31"),
    "Test 2025": ("2025-01-01", "2025-12-31"),
    "Test 2026 H1": ("2026-01-01", "2026-06-30"),
    "Test 2026 H2": ("2026-07-01", "2026-11-06"),
    "Combined Validation": ("2023-01-01", "2024-12-31"),
    "Combined Test": ("2025-01-01", "2026-11-06"),
    "Full Walk Forward": ("2023-01-01", "2026-11-06")
}


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    IMAGE_DIR.mkdir(exist_ok=True)

    print("Loading stock prices...", flush=True)

    prices = load_prices()

    print(f"Stocks: {len(prices.columns) - 1}")
    print(f"Trading dates: {len(prices)}")
    print(f"Transaction cost: {COST_BPS} bps")
    print("Rebalancing: annually")
    print("Leverage limit: 1.0")

    simulations = {}
    summary_rows = []
    concentration_rows = []
    weight_rows = []

    for method, name in METHODS.items():
        print(f"\nRunning {name}...", flush=True)

        targets = build_targets(prices, method)

        for date, weights in targets.items():
            assert abs(weights.sum() - 1.0) < 1e-8
            assert (weights >= 0).all()

            row = {
                "Strategy": name,
                "Date": date
            }

            row.update(concentration_metrics(weights))
            concentration_rows.append(row)

            for symbol, weight in weights.items():
                if weight > 1e-8:
                    weight_rows.append({
                        "Strategy": name,
                        "Date": date,
                        "Symbol": symbol,
                        "Weight": weight
                    })

        results = simulate(
            prices,
            targets,
            cost_bps=COST_BPS
        )

        simulations[name] = results

        results.to_csv(
            OUTPUT_DIR / f"{method}_daily.csv"
        )

        for period, (start, end) in PERIODS.items():
            subset = results.loc[start:end]

            for cost_label, column in [
                ("Before Costs", "Gross Return"),
                ("After Costs", "Net Return")
            ]:
                metrics = performance_metrics(
                    subset[column]
                )

                summary_rows.append({
                    "Strategy": name,
                    "Period": period,
                    "Costs": cost_label,
                    "Trading Days": len(subset),
                    **metrics,
                    "Turnover": subset["Turnover"].sum()
                })

        print(f"{name} complete.", flush=True)

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT_DIR / "performance_summary.csv",
        index=False
    )

    pd.DataFrame(concentration_rows).to_csv(
        OUTPUT_DIR / "concentration.csv",
        index=False
    )

    pd.DataFrame(weight_rows).to_csv(
        OUTPUT_DIR / "portfolio_weights.csv",
        index=False
    )

    test = summary[
        (summary["Period"] == "Combined Test")
        & (summary["Costs"] == "After Costs")
        ]

    print("\nFINAL OUT-OF-SAMPLE RESULTS")
    print("2025-01-01 through 2026-11-06")
    print(test.round(4).to_string(index=False))

    plot_growth(simulations)
    plot_sharpe(summary)
    plot_costs(summary)
    plot_drawdowns(simulations)

    print("\nExperiment complete.")
    print("Results saved to output/")
    print("Figures saved to images/")


def plot_growth(simulations):
    plt.figure(figsize=(10, 6))

    for name, results in simulations.items():
        returns = results.loc[
            "2025-01-01":, "Net Return"
        ]

        growth = (1 + returns).cumprod()
        plt.plot(growth.index, growth, label=name)

    plt.title("Out-of-Sample Portfolio Growth")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($1 Initial Investment)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "portfolio_growth.png",
        dpi=200
    )

    plt.close()


def plot_sharpe(summary):
    subset = summary[
        summary["Period"].isin([
            "Test 2025",
            "Test 2026 H1",
            "Test 2026 H2"
        ])
        & (summary["Costs"] == "After Costs")
        ]

    table = subset.pivot(
        index="Period",
        columns="Strategy",
        values="Sharpe Ratio"
    )

    table.plot(kind="bar", figsize=(10, 6))

    plt.title("Sharpe Ratio Across Test Windows")
    plt.xlabel("Test Period")
    plt.ylabel("Annualized Sharpe Ratio")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "sharpe_comparison.png",
        dpi=200
    )

    plt.close()


def plot_costs(summary):
    subset = summary[
        summary["Period"] == "Combined Test"
        ]

    table = subset.pivot(
        index="Strategy",
        columns="Costs",
        values="Cumulative Return"
    ) * 100

    table.plot(kind="bar", figsize=(10, 6))

    plt.title("Portfolio Returns With and Without Costs")
    plt.xlabel("Strategy")
    plt.ylabel("Cumulative Return (%)")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "transaction_costs.png",
        dpi=200
    )

    plt.close()


def plot_drawdowns(simulations):
    plt.figure(figsize=(10, 6))

    for name, results in simulations.items():
        returns = results.loc[
            "2025-01-01":, "Net Return"
        ]

        growth = (1 + returns).cumprod()

        drawdown = (
                           growth / growth.cummax().clip(lower=1.0) - 1
                   ) * 100

        plt.plot(
            drawdown.index,
            drawdown,
            label=name
        )

    plt.title("Out-of-Sample Portfolio Drawdowns")
    plt.xlabel("Date")
    plt.ylabel("Drawdown (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "drawdowns.png",
        dpi=200
    )

    plt.close()


if __name__ == "__main__":
    main()
