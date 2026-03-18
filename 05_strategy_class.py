"""
Module 5 — Refactor into a Strategy Class
==========================================
Goal: Move all the logic into a reusable class so we can easily swap
      symbols, timeframes, and MA parameters without duplicating code.

Concepts:
- What a class IS (blueprint vs instance)
- __init__ : the constructor — sets up state when you create an instance
- self : refers to the specific instance (like "this" in JS/Java)
- Methods : functions that belong to a class and can access self

Analogy:
  A class is like a recipe card for a cake.
  An instance is the actual cake you baked from that card.
  self.sugar is how much sugar YOUR cake has — a different cake might have less.

Run:
    python 05_strategy_class.py
"""

import ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class MACrossoverStrategy:
    """
    A simple Moving Average crossover strategy.

    Parameters
    ----------
    symbol    : str   — e.g. "BTC/USDT"
    timeframe : str   — e.g. "1h", "4h", "1d"
    fast      : int   — fast MA period
    slow      : int   — slow MA period
    capital   : float — starting capital in USDT
    """

    def __init__(self, symbol="BTC/USDT", timeframe="1h", fast=20, slow=50, capital=10_000.0):
        # Store config on the instance using self.<name>
        self.symbol    = symbol
        self.timeframe = timeframe
        self.fast      = fast
        self.slow      = slow
        self.capital   = capital

        # These will be populated later by our methods
        self.df     = None   # raw + indicator DataFrame
        self.trades = []     # list of completed trade dicts
        self.equity_curve = []

    # ── Data methods ──────────────────────────────────────────────────────────

    def fetch_data(self, limit=500):
        """Fetch OHLCV candles and store in self.df."""
        exchange = ccxt.binance({"enableRateLimit": True})
        raw = exchange.fetch_ohlcv(self.symbol, timeframe=self.timeframe, limit=limit)
        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp")
        self.df = df
        print(f"Fetched {len(df)} candles for {self.symbol} ({self.timeframe})")
        return self   # return self so calls can be chained: strat.fetch_data().add_indicators()

    # ── EXERCISE 1 ────────────────────────────────────────────────────────────
    # Implement add_indicators(self):
    #   - Add self.df["sma_fast"] using self.fast
    #   - Add self.df["sma_slow"] using self.slow
    #   - Drop NaN rows (df.dropna())
    #   - Return self  (for chaining)
    #
    # Hint: look at how fetch_data uses self.df and self.fast / self.slow
    #
    def add_indicators(self):
        # YOUR CODE HERE:
        self.df["sma_fast"] = self.df["close"].rolling(window=self.fast).mean()
        self.df["sma_slow"] = self.df["close"].rolling(window=self.slow).mean()
        self.df = self.df.dropna()
        return self

    # ── EXERCISE 2 ────────────────────────────────────────────────────────────
    # Implement generate_signals(self):
    #   - Detect bullish and bearish crossovers (same logic as Module 3)
    #   - Add self.df["signal"] column: 1 / -1 / 0
    #   - Return self
    #
    def generate_signals(self):
        # YOUR CODE HERE:
        df = self.df
        bullish = (df["sma_fast"] > df["sma_slow"]) & \
                  (df["sma_fast"].shift(1) <= df["sma_slow"].shift(1))
        bearish = (df["sma_fast"] < df["sma_slow"]) & \
                  (df["sma_fast"].shift(1) >= df["sma_slow"].shift(1))
        df["signal"] = 0
        df.loc[bullish, "signal"] = 1
        df.loc[bearish, "signal"] = -1
        return self

    # ── The backtest engine ───────────────────────────────────────────────────
    def run_backtest(self):
        """Simulate trades and build the equity curve."""
        equity      = self.capital
        in_position = False
        entry_price = 0.0
        self.trades = []
        self.equity_curve = []

        rows = list(self.df.itertuples())
        for i, row in enumerate(rows):
            mark = equity * (row.close / entry_price) if in_position else equity
            self.equity_curve.append({"timestamp": row.Index, "equity": mark})

            if i + 1 >= len(rows):
                break
            next_row = rows[i + 1]

            if row.signal == 1 and not in_position:
                in_position = True
                entry_price = next_row.open

            elif row.signal == -1 and in_position:
                exit_price  = next_row.open
                pnl_pct     = (exit_price - entry_price) / entry_price
                equity     *= (1 + pnl_pct)
                self.trades.append({
                    "entry":   entry_price,
                    "exit":    exit_price,
                    "pnl_pct": pnl_pct,
                })
                in_position = False
                entry_price = 0.0

        return self

    # ── Performance reporting ─────────────────────────────────────────────────
    def print_stats(self):
        """Print a performance summary."""
        if not self.trades:
            print("No trades executed.")
            return self

        t  = pd.DataFrame(self.trades)
        eq = pd.DataFrame(self.equity_curve).set_index("timestamp")

        total_return = (eq["equity"].iloc[-1] - self.capital) / self.capital * 100
        win_rate     = (t["pnl_pct"] > 0).mean() * 100
        max_dd       = ((eq["equity"] - eq["equity"].cummax()) / eq["equity"].cummax() * 100).min()
        sharpe       = (t["pnl_pct"].mean() / t["pnl_pct"].std()) * np.sqrt(8760) \
                       if t["pnl_pct"].std() > 0 else 0

        print(f"\n{'=' * 45}")
        print(f"  {self.symbol} {self.timeframe} | SMA{self.fast}/{self.slow}")
        print(f"{'=' * 45}")
        print(f"  Trades       : {len(self.trades)}")
        print(f"  Total return : {total_return:.2f}%")
        print(f"  Win rate     : {win_rate:.1f}%")
        print(f"  Max drawdown : {max_dd:.2f}%")
        print(f"  Sharpe       : {sharpe:.2f}")
        print(f"{'=' * 45}")
        return self

    def plot(self):
        """Plot price + MAs + equity curve."""
        eq = pd.DataFrame(self.equity_curve).set_index("timestamp")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        ax1.plot(self.df.index, self.df["close"],    color="black",  linewidth=0.8, alpha=0.6, label="Close")
        ax1.plot(self.df.index, self.df["sma_fast"], color="blue",   linewidth=1.0, label=f"SMA {self.fast}")
        ax1.plot(self.df.index, self.df["sma_slow"], color="orange", linewidth=1.0, label=f"SMA {self.slow}")
        ax1.set_ylabel("Price (USDT)")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        ax2.plot(eq.index, eq["equity"], color="purple", linewidth=1.2, label="Equity")
        ax2.axhline(self.capital, color="gray", linestyle="--", linewidth=0.8, label="Start")
        ax2.set_ylabel("Equity (USDT)")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

        fig.suptitle(f"{self.symbol} {self.timeframe} — SMA{self.fast}/{self.slow} Crossover", fontsize=13)
        plt.tight_layout()
        plt.show()
        return self


# ── Run it ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # The clean interface: chain the methods together
    strat = (
        MACrossoverStrategy(symbol="BTC/USDT", timeframe="1h", fast=20, slow=50)
        .fetch_data(limit=500)
        .add_indicators()
        .generate_signals()
        .run_backtest()
        .print_stats()
        .plot()
    )

    # ── EXERCISE 3 ────────────────────────────────────────────────────────────
    # Now that it's a class, you can easily run the same strategy on different
    # settings WITHOUT changing any code — just pass different arguments.
    #
    # Try these and compare the results:
    #
    # MACrossoverStrategy("ETH/USDT", "1h", fast=10, slow=30).fetch_data().add_indicators().generate_signals().run_backtest().print_stats()
    # MACrossoverStrategy("BTC/USDT", "4h", fast=20, slow=50).fetch_data().add_indicators().generate_signals().run_backtest().print_stats()
    #
    # Q: Which combination of fast/slow gives the best Sharpe ratio?
    #    Which gives the highest return? Are they the same setting?

    print("\nModule 5 complete. Move on to 06_live_bot.py when ready.")
