import pandas as pd
import requests
from io import StringIO
from pathlib import Path
from datetime import date

# Get the current S&P 500 companies
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

response = requests.get(
    url,
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=30,
)
response.raise_for_status()

tables = pd.read_html(StringIO(response.text))
stocks = next(
    table for table in tables
    if "Symbol" in table.columns and "Security" in table.columns
)

# Convert symbols to Yahoo Finance format
stocks["Yahoo Ticker"] = stocks["Symbol"].str.replace(
    ".", "-", regex=False
)

# Save the list
Path("data").mkdir(exist_ok=True)
stocks.to_csv("data/sp500_constituents.csv", index=False)

print("Source:", url)
print("Downloaded:", date.today())
print("Number of stock listings:", len(stocks))
print("\nFirst five stocks:")
print(stocks[["Symbol", "Security", "Yahoo Ticker"]].head())
print("\nSaved to data/sp500_constituents.csv")
