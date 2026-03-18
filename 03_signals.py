"""
Module 3 — Signal Generation
==============================
Goal: Detect MA crossovers and create a buy/sell signal column.

Concepts:
- Boolean Series (True/False columns) and how to combine them with & and |
- Crossover detection logic using shift(1)
- Visualising signals as markers on a chart

Run:
    python 03_signals.py
"""

import ccxt
import pandas as pd
import matplotlib.pyplot as plt

# ── Helpers from previous modules ────────────────────────────────────────────
def fetch_ohlcv(symbol="BTC/USDT", timeframe="1h", limit=500):
    exchange = ccxt.binance({"enableRateLimit": True})
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.set_index("timestamp")

def add_mas(df, fast=20, slow=50):
    df = df.copy()
    df["sma_fast"] = df["close"].rolling(window=fast).mean()
    df["sma_slow"] = df["close"].rolling(window=slow).mean()
    return df

# ── Load data ─────────────────────────────────────────────────────────────────
FAST, SLOW = 20, 50
df = add_mas(fetch_ohlcv(), fast=FAST, slow=SLOW)

# ── Concept: What is a crossover? ────────────────────────────────────────────
# A bullish crossover happens when the fast MA crosses ABOVE the slow MA.
# In English:
#   "Right now fast > slow, but one bar ago fast <= slow"
#
# In pandas boolean logic:
#   bullish = (df["sma_fast"] > df["sma_slow"]) & (df["sma_fast"].shift(1) <= df["sma_slow"].shift(1))
#
# Read the & as "AND" — both conditions must be True at the same row.
# The result is a boolean Series (True/False for every row).

# ── 1. Detect crossovers ──────────────────────────────────────────────────────
bullish_cross = (df["sma_fast"] > df["sma_slow"]) & \
                (df["sma_fast"].shift(1) <= df["sma_slow"].shift(1))

# ── EXERCISE 1 ────────────────────────────────────────────────────────────────
# Define bearish_cross: fast crosses BELOW slow.
# (Hint: flip the comparison operators.)
# YOUR CODE HERE:
# bearish_cross = ...


# ── 2. Create a signal column ─────────────────────────────────────────────────
# signal = 1  → buy (go long)
# signal = -1 → sell (go short / close long)
# signal = 0  → do nothing
#
# We start with all zeros, then overwrite where crossovers happen.

df["signal"] = 0
df.loc[bullish_cross, "signal"] = 1

# ── EXERCISE 2 ────────────────────────────────────────────────────────────────
# Set signal = -1 where bearish_cross is True.
# YOUR CODE HERE:


print("Signal value counts:")
print(df["signal"].value_counts().sort_index())

print("\nRows where a signal fired:")
print(df[df["signal"] != 0][["close", "sma_fast", "sma_slow", "signal"]].tail(10))

# ── 3. Plot price, MAs, and signal markers ────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df.index, df["close"],    label="Close",         color="black",  linewidth=0.8, alpha=0.6)
ax.plot(df.index, df["sma_fast"], label=f"SMA {FAST}",   color="blue",   linewidth=1.2)
ax.plot(df.index, df["sma_slow"], label=f"SMA {SLOW}",   color="orange", linewidth=1.2)

# Buy markers (green triangles pointing up)
buys = df[df["signal"] == 1]
ax.scatter(buys.index, buys["close"], marker="^", color="green", zorder=5, s=80, label="Buy")

# ── EXERCISE 3 ────────────────────────────────────────────────────────────────
# Add sell markers as red downward triangles (marker="v").
# YOUR CODE HERE:


ax.set_title(f"BTC/USDT 1h — MA Crossover Signals (SMA{FAST}/{SLOW})")
ax.set_ylabel("Price (USDT)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ── EXERCISE 4: Think about it ────────────────────────────────────────────────
# Q1: How many buy and sell signals did you get in 500 candles?
#     Is that a lot or a little? What does that tell you about this strategy?
#
# Q2: Looking at the chart, do the signals *visually* make sense?
#     Do buys happen when price is trending up? Do sells happen on downtrends?
#
# Q3: What would happen if you used FAST=5 and SLOW=10?
#     Try it — how does the signal count change? Is that better or worse?

print("\nModule 3 complete. Move on to 04_backtest.py when ready.")
