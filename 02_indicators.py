"""
Module 2 — Indicators (Rolling Windows)
=========================================
Goal: Add SMA and EMA columns to the DataFrame and plot them over price.

Concepts:
- rolling() — how a rolling window works
- shift(1) — why we shift signals back one bar (no lookahead bias)
- Plotting with matplotlib

Run:
    python 02_indicators.py
"""

import ccxt
import pandas as pd
import matplotlib.pyplot as plt

# ── Re-use the fetch logic from Module 1 ─────────────────────────────────────
def fetch_ohlcv(symbol="BTC/USDT", timeframe="1h", limit=500):
    exchange = ccxt.binance({"enableRateLimit": True})
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp")
    return df

df = fetch_ohlcv()
print(f"Fetched {len(df)} candles.")

# ── Concept: What is a rolling window? ───────────────────────────────────────
# Imagine sliding a window of size N along a list of prices.
# At each position, you compute something (e.g. the mean) of the values inside.
# That gives you a "smoothed" version of the series — noise is reduced.
#
# Example for window=3 over [10, 12, 11, 14, 13]:
#   Position 0: [10]           → NaN (not enough data yet)
#   Position 1: [10, 12]       → NaN
#   Position 2: [10, 12, 11]   → mean = 11.0
#   Position 3: [12, 11, 14]   → mean = 12.33
#   Position 4: [11, 14, 13]   → mean = 12.67

# ── 1. Simple Moving Average (SMA) ───────────────────────────────────────────
FAST = 20   # fast MA period
SLOW = 50   # slow MA period

df["sma_fast"] = df["close"].rolling(window=FAST).mean()
df["sma_slow"] = df["close"].rolling(window=SLOW).mean()

print("\n--- First rows with MAs (notice NaN at the top) ---")
print(df[["close", "sma_fast", "sma_slow"]].head(60).tail(15))

# ── EXERCISE 1: EMA ───────────────────────────────────────────────────────────
# EMA (Exponential Moving Average) gives MORE weight to recent prices.
# pandas makes this easy with .ewm(span=N).mean()
#
# Add two columns: "ema_fast" (span=FAST) and "ema_slow" (span=SLOW)
# YOUR CODE HERE:
# df["ema_fast"] = ...
# df["ema_slow"] = ...


# ── 2. Understanding shift(1) — avoiding lookahead bias ──────────────────────
# Lookahead bias = accidentally using future data to make a "past" decision.
# This makes backtests look great but fail in live trading.
#
# When we detect a crossover on bar N, we should only trade on bar N+1
# (because bar N's close isn't known until the bar closes).
#
# shift(1) moves values DOWN by 1 row:
#   Original:  [NaN, 1, 2, 3, 4]
#   shifted:   [NaN, NaN, 1, 2, 3]
#
# So at row i, shift(1) gives you the value from row i-1 (the previous bar).

print("\n--- shift(1) demo ---")
demo = df["sma_fast"].tail(5).copy()
print(pd.DataFrame({"now": demo, "prev_bar": demo.shift(1)}))

# ── 3. Plot price + both MAs ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df.index, df["close"],    label="BTC/USDT Close", color="black",  linewidth=0.8, alpha=0.7)
ax.plot(df.index, df["sma_fast"], label=f"SMA {FAST}",    color="blue",   linewidth=1.2)
ax.plot(df.index, df["sma_slow"], label=f"SMA {SLOW}",    color="orange", linewidth=1.2)

# ── EXERCISE 2 ────────────────────────────────────────────────────────────────
# Add your EMA lines to the same chart.
# Use dashed lines (linestyle="--") to visually separate SMA vs EMA.
# YOUR CODE HERE:


ax.set_title(f"{df.index[0].date()} → {df.index[-1].date()}  |  BTC/USDT 1h")
ax.set_ylabel("Price (USDT)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ── EXERCISE 3: Think about it ────────────────────────────────────────────────
# With FAST=20 and SLOW=50:
# Q1: How many candles at the START of the DataFrame will have NaN for sma_slow?
# Q2: Why does EMA never have NaN (even on the very first bar)?
# Q3: Which MA do you think reacts faster to sudden price moves — SMA or EMA?
#     (Plot them together and observe.)

print("\nModule 2 complete. Move on to 03_signals.py when ready.")
