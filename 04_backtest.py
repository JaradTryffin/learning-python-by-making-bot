"""
Module 4 — Backtesting Engine (from scratch)
=============================================
Goal: Simulate trades from the signals and measure real performance.

Concepts:
- Iterating over a DataFrame row by row (.itertuples())
- Tracking trade state (are we in a position or not?)
- Equity curve: how our account balance changes over time
- Key metrics: total return, win rate, max drawdown, Sharpe ratio

Why build it from scratch?
  Libraries like backtrader are fine, but building it yourself means
  you truly understand what "backtesting" measures — and its limits.

Run:
    python 04_backtest.py
"""

import ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── Helpers (carry-forward from Modules 1-3) ─────────────────────────────────
def fetch_ohlcv(symbol="BTC/USDT", timeframe="1h", limit=500):
    exchange = ccxt.binance({"enableRateLimit": True})
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.set_index("timestamp")

def add_signals(df, fast=20, slow=50):
    df = df.copy()
    df["sma_fast"] = df["close"].rolling(window=fast).mean()
    df["sma_slow"] = df["close"].rolling(window=slow).mean()
    bullish = (df["sma_fast"] > df["sma_slow"]) & (df["sma_fast"].shift(1) <= df["sma_slow"].shift(1))
    bearish = (df["sma_fast"] < df["sma_slow"]) & (df["sma_fast"].shift(1) >= df["sma_slow"].shift(1))
    df["signal"] = 0
    df.loc[bullish, "signal"] = 1
    df.loc[bearish, "signal"] = -1
    return df

# ── Load data ─────────────────────────────────────────────────────────────────
df = add_signals(fetch_ohlcv(limit=500))
df = df.dropna()   # drop rows where MAs haven't warmed up yet

# ── The Backtest Loop ─────────────────────────────────────────────────────────
# We'll simulate a simple long-only strategy:
#   - Buy at the next bar's open when signal == 1
#   - Sell at the next bar's open when signal == -1
#   - Only one position at a time
#
# State we need to track:
#   in_position  : bool   — are we currently holding BTC?
#   entry_price  : float  — price we bought at
#   equity       : float  — current account value
#   trades       : list   — record of completed trades

INITIAL_CAPITAL = 10_000.0    # starting USDT
POSITION_SIZE   = 1.0         # fraction of capital to deploy (1.0 = 100%)

equity      = INITIAL_CAPITAL
in_position = False
entry_price = 0.0
trades      = []
equity_curve = []

# We iterate over rows using .itertuples() — faster than .iterrows()
# .itertuples() gives us named tuples: row.Index, row.close, row.signal, etc.
rows = list(df.itertuples())

for i, row in enumerate(rows):
    # Record equity at the start of every bar
    if in_position:
        # Mark-to-market: what's our unrealised equity right now?
        current_equity = equity * (row.close / entry_price)
    else:
        current_equity = equity
    equity_curve.append({"timestamp": row.Index, "equity": current_equity})

    # We can only act on the NEXT bar's open (bar N signal → bar N+1 entry)
    # So we look ahead one bar when a signal fires
    if i + 1 >= len(rows):
        break                 # no next bar — skip
    next_row = rows[i + 1]

    # ── EXERCISE 1: Entry logic ───────────────────────────────────────────────
    # Fill in the condition for entering a long position.
    # We want to buy when:
    #   - signal == 1 (bullish crossover just happened)
    #   - AND we are NOT already in a position
    #
    # When we enter:
    #   - set in_position = True
    #   - record the entry_price as next_row.open
    #   (We're buying at the open of the NEXT bar)
    #
    # YOUR CODE HERE:
    if row.signal == 1 and not in_position:
        in_position = True
        entry_price = next_row.open
        # (Scaffold — delete this comment when you fill it in)

    # ── EXERCISE 2: Exit logic ────────────────────────────────────────────────
    # Fill in the condition for exiting the position.
    # We want to sell when:
    #   - signal == -1 (bearish crossover)
    #   - AND we ARE in a position
    #
    # When we exit:
    #   - calculate pnl_pct: percentage gain/loss on this trade
    #   - update equity: equity = equity * (1 + pnl_pct)
    #   - record the trade in the trades list (see format below)
    #   - set in_position = False, entry_price = 0.0
    #
    # Trade record format:
    #   {"entry": entry_price, "exit": next_row.open, "pnl_pct": pnl_pct}
    #
    # YOUR CODE HERE:
    elif row.signal == -1 and in_position:
        exit_price = next_row.open
        pnl_pct    = (exit_price - entry_price) / entry_price
        equity     = equity * (1 + pnl_pct)
        trades.append({"entry": entry_price, "exit": exit_price, "pnl_pct": pnl_pct})
        in_position = False
        entry_price = 0.0

# ── Performance Metrics ───────────────────────────────────────────────────────
def compute_metrics(trades, equity_curve, initial_capital):
    if not trades:
        print("No trades executed.")
        return

    trades_df = pd.DataFrame(trades)
    eq_df     = pd.DataFrame(equity_curve).set_index("timestamp")

    total_return = (eq_df["equity"].iloc[-1] - initial_capital) / initial_capital * 100
    win_rate     = (trades_df["pnl_pct"] > 0).mean() * 100
    avg_win      = trades_df.loc[trades_df["pnl_pct"] > 0, "pnl_pct"].mean() * 100
    avg_loss     = trades_df.loc[trades_df["pnl_pct"] < 0, "pnl_pct"].mean() * 100

    # Max drawdown: largest peak-to-trough decline in equity
    rolling_max  = eq_df["equity"].cummax()
    drawdown     = (eq_df["equity"] - rolling_max) / rolling_max * 100
    max_drawdown = drawdown.min()

    # Sharpe ratio (annualised): mean return / std return * sqrt(periods per year)
    # For 1h bars: 365 * 24 = 8760 periods per year
    pnl_series = trades_df["pnl_pct"]
    sharpe = (pnl_series.mean() / pnl_series.std()) * np.sqrt(8760) if pnl_series.std() > 0 else 0

    print("=" * 40)
    print("  BACKTEST RESULTS")
    print("=" * 40)
    print(f"  Trades executed : {len(trades)}")
    print(f"  Total return    : {total_return:.2f}%")
    print(f"  Win rate        : {win_rate:.1f}%")
    print(f"  Avg win         : {avg_win:.2f}%")
    print(f"  Avg loss        : {avg_loss:.2f}%")
    print(f"  Max drawdown    : {max_drawdown:.2f}%")
    print(f"  Sharpe ratio    : {sharpe:.2f}")
    print("=" * 40)

    return eq_df

eq_df = compute_metrics(trades, equity_curve, INITIAL_CAPITAL)

# ── Plot equity curve ─────────────────────────────────────────────────────────
if eq_df is not None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(df.index, df["close"], label="BTC/USDT Close", color="black", linewidth=0.8, alpha=0.6)
    ax1.plot(df.index, df["sma_fast"], label="SMA 20", color="blue",   linewidth=1.0)
    ax1.plot(df.index, df["sma_slow"], label="SMA 50", color="orange", linewidth=1.0)
    ax1.set_ylabel("Price (USDT)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(eq_df.index, eq_df["equity"], label="Equity", color="purple", linewidth=1.2)
    ax2.axhline(INITIAL_CAPITAL, color="gray", linestyle="--", linewidth=0.8, label="Initial capital")
    ax2.set_ylabel("Account Value (USDT)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.suptitle("BTC/USDT 1h — MA Crossover Backtest", fontsize=13)
    plt.tight_layout()
    plt.show()

# ── EXERCISE 3: Think about it ────────────────────────────────────────────────
# Q1: The backtest doesn't account for trading fees. Binance charges ~0.1% per trade.
#     How would you modify the exit logic to subtract a fee on each trade?
#     (Hint: pnl_pct = (exit - entry) / entry  →  subtract 0.002 for round-trip fee)
#
# Q2: The backtest is long-only. What would you need to change to also go SHORT
#     when signal == -1?
#
# Q3: What does a Sharpe ratio > 1 mean? > 2? Look it up if you're not sure.

print("\nModule 4 complete. Move on to 05_strategy_class.py when ready.")
