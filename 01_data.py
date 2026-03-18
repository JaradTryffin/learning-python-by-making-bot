"""
Module 1 — Data Foundation
===========================
Goal: Fetch BTC/USDT 1h candles from Binance and understand the data structure.

Concepts:
- What a DataFrame is (think: a spreadsheet in code)
- OHLCV data (Open, High, Low, Close, Volume)
- Fetching market data via ccxt

Install dependencies first:
    pip install ccxt pandas numpy matplotlib python-dotenv

Run:
    python 01_data.py
"""

import ccxt
import pandas as pd

# ── 1. Connect to Binance (no API keys needed for public market data) ─────────
exchange = ccxt.binance({
    "enableRateLimit": True,  # be polite to the server
})

# ── 2. Fetch OHLCV candles ────────────────────────────────────────────────────
# ccxt returns a list of lists: [[timestamp, open, high, low, close, volume], ...]
symbol    = "BTC/USDT"
timeframe = "1h"
limit     = 500          # number of candles to fetch

print(f"Fetching {limit} candles for {symbol} ({timeframe})...")
raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)

# ── 3. Turn the raw list into a DataFrame ────────────────────────────────────
# A DataFrame is like a table: rows = candles, columns = OHLCV fields.
# Think of it as a dict of lists where every key is a column name.
df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])

# Convert the Unix timestamp (milliseconds) to a human-readable datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
df = df.set_index("timestamp")   # use timestamp as the row label (index)

# ── 4. Explore the data ───────────────────────────────────────────────────────
print("\n--- Shape (rows, columns) ---")
print(df.shape)          # how many candles and columns do we have?

print("\n--- Column names ---")
print(df.columns.tolist())

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Last 5 rows ---")
print(df.tail())

print("\n--- Basic statistics ---")
print(df.describe())

# ── EXERCISE 1 ────────────────────────────────────────────────────────────────
# Q: How would you select ONLY the 'close' column?
# Hint: df["column_name"] returns a Series (a single column).
#
# Try it: print the last 10 closing prices.
# YOUR CODE HERE:

close_price = df["close"]
print(close_price.tail(10))

# ── EXERCISE 2 ────────────────────────────────────────────────────────────────
# Q: How would you filter the DataFrame to only show rows from 2025 onward?
# Hint: df.index is a DatetimeIndex, so you can compare it to a date string.
#   e.g.  df[df.index >= "2025-01-01"]
#
# YOUR CODE HERE:
upward_2025 = df[df.index > "2025-01-01"]
print(upward_2025)

# ── EXERCISE 3 ────────────────────────────────────────────────────────────────
# Q: What was the single highest closing price in this dataset?
# Hint: pandas Series have a .max() method.
#
# YOUR CODE HERE:
print(close_price.max())

print("\nModule 1 complete. Move on to 02_indicators.py when ready.")
