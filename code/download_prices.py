import argparse
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

START = "2019-01-02"
END = "2026-11-09"

DATA_DIR = Path("data")
PRICE_DIR = DATA_DIR / "prices"
PRICE_DIR.mkdir(parents=True, exist_ok=True)


def download_prices(limit=None):
    stocks = pd.read_csv(DATA_DIR / "sp500_constituents.csv")
    tickers = stocks["Yahoo Ticker"].dropna().unique().tolist()

    if limit is not None:
        tickers = tickers[:limit]

    # SPY is our market benchmark
    if "SPY" not in tickers:
        tickers.append("SPY")

    print(f"Downloading {len(tickers)} tickers...")
    print(f"Date range: {START} to {END}")
    print()

    successful = []
    failed = []

    batch_size = 20

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]

        print(f"Batch {i // batch_size + 1}: {len(batch)} tickers")

        try:
            data = yf.download(
                batch,
                start=START,
                end=END,
                auto_adjust=True,
                progress=False,
                threads=False,
                group_by="column",
            )

            for ticker in batch:
                try:
                    prices = data["Close"][ticker].dropna()

                    if prices.empty:
                        failed.append(ticker)
                        continue

                    result = prices.to_frame(name="Close")
                    result.index.name = "Date"
                    result.to_csv(PRICE_DIR / f"{ticker}.csv")

                    successful.append({
                        "Ticker": ticker,
                        "Rows": len(result),
                        "First Date": str(result.index.min().date()),
                        "Last Date": str(result.index.max().date()),
                    })

                except (KeyError, TypeError):
                    failed.append(ticker)

        except Exception as error:
            print(f"Batch error: {error}")
            failed.extend(batch)

        time.sleep(2)

    summary = pd.DataFrame(successful)
    summary.to_csv(DATA_DIR / "download_summary.csv", index=False)

    print("\nDOWNLOAD COMPLETE")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("Failed tickers:", failed)

    print("\nFirst five successful stocks:")
    print(summary.head().to_string(index=False))

    print("\nSample price data:")
    sample = pd.read_csv(PRICE_DIR / "SPY.csv")
    print(sample.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    download_prices(args.limit)
    