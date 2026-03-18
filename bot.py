"""
Module 7 — Unified Bot
========================
Goal: One entry point that handles both backtesting and live trading,
      driven by a config file and command-line arguments.

Concepts:
- argparse: read --mode backtest / --mode live from the command line
- json: load config from a file so nothing is hardcoded
- python-dotenv: API keys come from a .env file, never the source code

Usage:
    python bot.py --mode backtest
    python bot.py --mode live
    python bot.py --mode backtest --symbol ETH/USDT --fast 10 --slow 30
    python bot.py --help

Before running live mode, complete the .env setup described in 06_live_bot.py.
"""

import os
import sys
import json
import time
import argparse
import ccxt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════

def load_config(path="config.json"):
    """Load base config from JSON file."""
    with open(path) as f:
        return json.load(f)

def parse_args(config):
    """
    Parse CLI arguments. CLI args override config.json values.

    --mode is required. Everything else is optional and falls back to config.json.
    """
    parser = argparse.ArgumentParser(
        description="MA Crossover Trading Bot",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--mode",      required=True, choices=["backtest", "live"],
                        help="Run a backtest on historical data, or trade live.")
    parser.add_argument("--symbol",    default=config["symbol"],
                        help="Trading pair, e.g. BTC/USDT")
    parser.add_argument("--timeframe", default=config["timeframe"],
                        help="Candle timeframe, e.g. 1h, 4h, 1d")
    parser.add_argument("--fast",      type=int, default=config["fast_ma"],
                        help="Fast MA period")
    parser.add_argument("--slow",      type=int, default=config["slow_ma"],
                        help="Slow MA period")
    parser.add_argument("--capital",   type=float, default=config["initial_capital"],
                        help="Starting capital for backtest (USDT)")
    parser.add_argument("--risk",      type=float, default=config["risk_pct"],
                        help="Fraction of balance to risk per trade (live mode)")
    parser.add_argument("--limit",     type=int, default=config["candle_limit"],
                        help="Number of historical candles to fetch")
    parser.add_argument("--no-plot",   action="store_true",
                        help="Skip chart rendering (useful on headless servers)")
    return parser.parse_args()

# ═══════════════════════════════════════════════════════════════════════════════
# Strategy (consolidated from Modules 1-5)
# ═══════════════════════════════════════════════════════════════════════════════

class MACrossoverStrategy:
    def __init__(self, symbol, timeframe, fast, slow, capital):
        self.symbol    = symbol
        self.timeframe = timeframe
        self.fast      = fast
        self.slow      = slow
        self.capital   = capital
        self.df        = None
        self.trades    = []
        self.equity_curve = []

    # ── Data ──────────────────────────────────────────────────────────────────
    def fetch_data(self, exchange, limit=500):
        raw = exchange.fetch_ohlcv(self.symbol, timeframe=self.timeframe, limit=limit)
        df  = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        self.df = df.set_index("timestamp")
        return self

    def add_indicators(self):
        self.df["sma_fast"] = self.df["close"].rolling(window=self.fast).mean()
        self.df["sma_slow"] = self.df["close"].rolling(window=self.slow).mean()
        self.df = self.df.dropna()
        return self

    def generate_signals(self):
        df      = self.df
        bullish = (df["sma_fast"] > df["sma_slow"]) & (df["sma_fast"].shift(1) <= df["sma_slow"].shift(1))
        bearish = (df["sma_fast"] < df["sma_slow"]) & (df["sma_fast"].shift(1) >= df["sma_slow"].shift(1))
        df["signal"] = 0
        df.loc[bullish, "signal"] =  1
        df.loc[bearish, "signal"] = -1
        return self

    # ── Backtest ──────────────────────────────────────────────────────────────
    def run_backtest(self):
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
                pnl_pct    = (next_row.open - entry_price) / entry_price
                equity    *= (1 + pnl_pct)
                self.trades.append({"entry": entry_price, "exit": next_row.open, "pnl_pct": pnl_pct})
                in_position = False
                entry_price = 0.0
        return self

    def print_stats(self):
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
        print(f"  BACKTEST: {self.symbol} {self.timeframe}  SMA{self.fast}/{self.slow}")
        print(f"{'=' * 45}")
        print(f"  Trades       : {len(self.trades)}")
        print(f"  Total return : {total_return:.2f}%")
        print(f"  Win rate     : {win_rate:.1f}%")
        print(f"  Max drawdown : {max_dd:.2f}%")
        print(f"  Sharpe       : {sharpe:.2f}")
        print(f"{'=' * 45}")
        return self

    def plot(self):
        eq = pd.DataFrame(self.equity_curve).set_index("timestamp")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        ax1.plot(self.df.index, self.df["close"],    color="black",  linewidth=0.8, alpha=0.6, label="Close")
        ax1.plot(self.df.index, self.df["sma_fast"], color="blue",   linewidth=1.0, label=f"SMA {self.fast}")
        ax1.plot(self.df.index, self.df["sma_slow"], color="orange", linewidth=1.0, label=f"SMA {self.slow}")
        buys  = self.df[self.df["signal"] ==  1]
        sells = self.df[self.df["signal"] == -1]
        ax1.scatter(buys.index,  buys["close"],  marker="^", color="green", s=70, zorder=5, label="Buy")
        ax1.scatter(sells.index, sells["close"], marker="v", color="red",   s=70, zorder=5, label="Sell")
        ax1.set_ylabel("Price (USDT)")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        ax2.plot(eq.index, eq["equity"], color="purple", linewidth=1.2, label="Equity")
        ax2.axhline(self.capital, color="gray", linestyle="--", linewidth=0.8, label="Start")
        ax2.set_ylabel("Equity (USDT)")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)

        fig.suptitle(f"{self.symbol} {self.timeframe} — SMA{self.fast}/{self.slow} Backtest")
        plt.tight_layout()
        plt.show()
        return self

# ═══════════════════════════════════════════════════════════════════════════════
# Live trading (consolidated from Module 6)
# ═══════════════════════════════════════════════════════════════════════════════

def connect_exchange(use_testnet=True):
    api_key    = os.getenv("BINANCE_TESTNET_KEY") if use_testnet else os.getenv("BINANCE_API_KEY")
    api_secret = os.getenv("BINANCE_TESTNET_SECRET") if use_testnet else os.getenv("BINANCE_API_SECRET")

    if not api_key or not api_secret:
        env_var = "BINANCE_TESTNET_KEY / BINANCE_TESTNET_SECRET" if use_testnet \
                  else "BINANCE_API_KEY / BINANCE_API_SECRET"
        raise EnvironmentError(f"Missing credentials: set {env_var} in .env")

    exchange = ccxt.binance({"apiKey": api_key, "secret": api_secret, "enableRateLimit": True})
    if use_testnet:
        exchange.set_sandbox_mode(True)
        print("Connected to Binance TESTNET")
    return exchange

def get_latest_signal(exchange, symbol, timeframe, fast, slow):
    """Return signal for the most recently *closed* bar."""
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=slow + 5)
    df  = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp")
    df["sma_fast"] = df["close"].rolling(window=fast).mean()
    df["sma_slow"] = df["close"].rolling(window=slow).mean()
    df = df.dropna()
    if len(df) < 2:
        return 0
    prev, curr = df.iloc[-2], df.iloc[-1]
    if curr["sma_fast"] > curr["sma_slow"] and prev["sma_fast"] <= prev["sma_slow"]:
        return 1
    if curr["sma_fast"] < curr["sma_slow"] and prev["sma_fast"] >= prev["sma_slow"]:
        return -1
    return 0

def run_live(exchange, args, config):
    """Main polling loop for live trading."""
    symbol    = args.symbol
    timeframe = args.timeframe
    fast      = args.fast
    slow      = args.slow
    risk_pct  = args.risk
    interval  = config["poll_interval_seconds"]

    print(f"\nLive bot: {symbol} {timeframe}  SMA{fast}/{slow}  risk={risk_pct*100:.0f}%")
    print(f"Polling every {interval}s. Press Ctrl+C to stop.\n")

    while True:
        try:
            ts       = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            signal   = get_latest_signal(exchange, symbol, timeframe, fast, slow)
            balance  = exchange.fetch_balance()
            base     = symbol.split("/")[0]
            position = balance.get(base, {}).get("free", 0.0)
            in_trade = position > 0.0001

            print(f"[{ts}] signal={signal:+d}  {base}={position:.6f}")

            # ── EXERCISE ──────────────────────────────────────────────────────
            # This is the live trading logic. Fill in the buy / sell branches.
            # Use the same pattern from 06_live_bot.py.
            # YOUR CODE HERE:
            if signal == 1 and not in_trade:
                usdt_free  = balance["USDT"]["free"]
                amount_usd = usdt_free * risk_pct
                ticker     = exchange.fetch_ticker(symbol)
                qty        = exchange.amount_to_precision(symbol, amount_usd / ticker["last"])
                if float(qty) > 0:
                    print(f"  → BUY {qty} {base}")
                    order = exchange.create_market_buy_order(symbol, float(qty))
                    print(f"  ✓ {order['id']}")

            elif signal == -1 and in_trade:
                qty = exchange.amount_to_precision(symbol, position)
                print(f"  → SELL {qty} {base}")
                order = exchange.create_market_sell_order(symbol, float(qty))
                print(f"  ✓ {order['id']}")

        except ccxt.NetworkError as e:
            print(f"  Network error: {e}")
        except ccxt.ExchangeError as e:
            print(f"  Exchange error: {e}")
        except KeyboardInterrupt:
            print("\nBot stopped.")
            break
        except Exception as e:
            print(f"  Error: {e}")

        time.sleep(interval)

# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    config = load_config()
    args   = parse_args(config)

    # Public exchange client (no keys needed) for data fetching
    public_exchange = ccxt.binance({"enableRateLimit": True})

    if args.mode == "backtest":
        print(f"Running backtest: {args.symbol} {args.timeframe}  SMA{args.fast}/{args.slow}")
        strat = MACrossoverStrategy(
            symbol    = args.symbol,
            timeframe = args.timeframe,
            fast      = args.fast,
            slow      = args.slow,
            capital   = args.capital,
        )
        strat.fetch_data(public_exchange, limit=args.limit) \
             .add_indicators() \
             .generate_signals() \
             .run_backtest() \
             .print_stats()

        if not args.no_plot:
            strat.plot()

    elif args.mode == "live":
        exchange = connect_exchange(use_testnet=config["use_testnet"])
        run_live(exchange, args, config)

if __name__ == "__main__":
    main()

# ── EXERCISE: Think about it ─────────────────────────────────────────────────
# Q1: Run `python bot.py --help` — where does the help text come from?
#     Try `python bot.py --mode backtest --fast 10 --slow 30 --symbol ETH/USDT`
#
# Q2: What would you add to config.json if you wanted to support multiple
#     symbols at once (a portfolio)?
#
# Q3: How would you save the backtest results to a CSV file automatically?
#     (Hint: pd.DataFrame(strat.trades).to_csv("results.csv"))
#
# Q4: What's the ONE thing that would make this bot dangerous to run live?
#     (Answer: no stop-loss / risk controls — price can go against you indefinitely)
