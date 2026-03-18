"""
Module 6 — Live Trading (Binance Testnet)
==========================================
Goal: Run the MA crossover strategy against Binance Testnet (paper money).

Concepts:
- Polling loop: fetch candle → compute signal → place order (if triggered)
- Idempotency: don't re-enter if we're already in a position
- Position sizing: only risk a fixed % of capital per trade
- API keys: loaded from a .env file (NEVER hardcode them)

Setup steps:
  1. Create a Binance Testnet account at https://testnet.binance.vision/
  2. Generate API key + secret on that page
  3. Create a .env file in this folder with:
        BINANCE_TESTNET_KEY=your_key_here
        BINANCE_TESTNET_SECRET=your_secret_here
  4. pip install python-dotenv  (if not already installed)

Run:
    python 06_live_bot.py

Press Ctrl+C to stop the bot.
"""

import os
import time
import ccxt
import pandas as pd
from dotenv import load_dotenv

load_dotenv()   # reads .env and sets environment variables

# ── Configuration ─────────────────────────────────────────────────────────────
SYMBOL         = "BTC/USDT"
TIMEFRAME      = "1h"
FAST_MA        = 20
SLOW_MA        = 50
RISK_PCT       = 0.02          # risk 2% of account balance per trade
POLL_INTERVAL  = 60            # seconds between candle checks (1h ≈ 3600, use 60 for testing)
USE_TESTNET    = True          # ALWAYS True until you're confident in the strategy

# ── Connect to exchange ───────────────────────────────────────────────────────
def connect():
    api_key    = os.getenv("BINANCE_TESTNET_KEY")
    api_secret = os.getenv("BINANCE_TESTNET_SECRET")

    if not api_key or not api_secret:
        raise EnvironmentError(
            "Missing API credentials. "
            "Create a .env file with BINANCE_TESTNET_KEY and BINANCE_TESTNET_SECRET."
        )

    exchange = ccxt.binance({
        "apiKey":        api_key,
        "secret":        api_secret,
        "enableRateLimit": True,
    })

    if USE_TESTNET:
        # Point ccxt at the testnet endpoints instead of live Binance
        exchange.set_sandbox_mode(True)
        print("Connected to Binance TESTNET (paper trading)")
    else:
        print("WARNING: Connected to LIVE Binance — real money!")

    return exchange

# ── Indicator helpers ─────────────────────────────────────────────────────────
def compute_signal(exchange, symbol, timeframe, fast, slow):
    """
    Fetch the latest candles, compute MAs, and return the signal
    for the most recently *closed* bar.

    Returns: 1 (buy), -1 (sell), or 0 (no signal)
    """
    # Fetch enough candles to fill both MAs (plus a buffer)
    limit = slow + 5
    raw   = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df    = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp")

    df["sma_fast"] = df["close"].rolling(window=fast).mean()
    df["sma_slow"] = df["close"].rolling(window=slow).mean()
    df = df.dropna()

    # We look at the SECOND-TO-LAST row (last closed bar).
    # The very last row is the current in-progress candle — it hasn't closed yet!
    if len(df) < 2:
        return 0

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    bullish = curr["sma_fast"] > curr["sma_slow"] and prev["sma_fast"] <= prev["sma_slow"]
    bearish = curr["sma_fast"] < curr["sma_slow"] and prev["sma_fast"] >= prev["sma_slow"]

    if bullish:
        return 1
    if bearish:
        return -1
    return 0

# ── Position sizing ───────────────────────────────────────────────────────────
def get_position_size(exchange, symbol, risk_pct):
    """
    Calculate how much BTC to buy based on current account balance and risk %.

    Returns: quantity in BTC (float), rounded to exchange precision
    """
    balance    = exchange.fetch_balance()
    usdt_free  = balance["USDT"]["free"]
    amount_usd = usdt_free * risk_pct

    ticker     = exchange.fetch_ticker(symbol)
    price      = ticker["last"]
    quantity   = amount_usd / price

    # Round down to exchange's allowed precision (avoids order rejection)
    market   = exchange.market(symbol)
    quantity = exchange.amount_to_precision(symbol, quantity)
    return float(quantity), price

# ── Order helpers ─────────────────────────────────────────────────────────────
def place_market_buy(exchange, symbol, quantity):
    print(f"  → Placing MARKET BUY  {quantity} {symbol}")
    order = exchange.create_market_buy_order(symbol, quantity)
    print(f"  ✓ Order filled: {order['id']}  avg price: {order.get('average', 'N/A')}")
    return order

def place_market_sell(exchange, symbol, quantity):
    print(f"  → Placing MARKET SELL {quantity} {symbol}")
    order = exchange.create_market_sell_order(symbol, quantity)
    print(f"  ✓ Order filled: {order['id']}  avg price: {order.get('average', 'N/A')}")
    return order

def get_open_position(exchange, symbol):
    """Return the amount of base currency (BTC) we currently hold, or 0."""
    balance = exchange.fetch_balance()
    base    = symbol.split("/")[0]   # "BTC" from "BTC/USDT"
    return balance[base]["free"] if base in balance else 0.0

# ── Main loop ─────────────────────────────────────────────────────────────────
def run_live(exchange):
    """
    Polling loop: every POLL_INTERVAL seconds, check for a new signal
    and trade if appropriate.

    Key design principles:
      1. Idempotency — always check if we're already in a position before entering.
      2. Never hardcode quantities — always derive from account balance.
      3. Log everything — you need a paper trail if something goes wrong.
    """
    print(f"\nStarting live bot: {SYMBOL} {TIMEFRAME}  SMA{FAST_MA}/{SLOW_MA}")
    print(f"Risk per trade: {RISK_PCT*100:.0f}%  |  Poll interval: {POLL_INTERVAL}s")
    print("Press Ctrl+C to stop.\n")

    while True:
        try:
            timestamp = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            signal    = compute_signal(exchange, SYMBOL, TIMEFRAME, FAST_MA, SLOW_MA)
            position  = get_open_position(exchange, SYMBOL)
            in_trade  = position > 0.0001   # small threshold to handle dust

            print(f"[{timestamp}] signal={signal:+d}  position={position:.6f} BTC")

            # ── EXERCISE 1 ────────────────────────────────────────────────────
            # Implement the buy logic:
            #   - If signal == 1 AND we are NOT in a position → buy
            #   - Use get_position_size() to calculate quantity
            #   - Call place_market_buy()
            #
            # YOUR CODE HERE:
            if signal == 1 and not in_trade:
                qty, price = get_position_size(exchange, SYMBOL, RISK_PCT)
                if qty > 0:
                    place_market_buy(exchange, SYMBOL, qty)

            # ── EXERCISE 2 ────────────────────────────────────────────────────
            # Implement the sell logic:
            #   - If signal == -1 AND we ARE in a position → sell the full position
            #   - Use the actual position amount (not a recalculated size)
            #   - Call place_market_sell()
            #
            # YOUR CODE HERE:
            elif signal == -1 and in_trade:
                qty = exchange.amount_to_precision(SYMBOL, position)
                place_market_sell(exchange, SYMBOL, float(qty))

        except ccxt.NetworkError as e:
            print(f"  Network error: {e} — retrying in {POLL_INTERVAL}s")
        except ccxt.ExchangeError as e:
            print(f"  Exchange error: {e} — check logs")
        except KeyboardInterrupt:
            print("\nBot stopped by user.")
            break
        except Exception as e:
            print(f"  Unexpected error: {e}")

        time.sleep(POLL_INTERVAL)

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    exchange = connect()
    run_live(exchange)

# ── EXERCISE 3: Think about it ────────────────────────────────────────────────
# Q1: Why do we look at the SECOND-TO-LAST candle instead of the last one?
#     What happens if we use the current (unclosed) candle?
#
# Q2: We poll every 60 seconds, but the candles are 1h.
#     Could the signal fire multiple times per candle? How would you prevent
#     the bot from placing duplicate orders? (Hint: think about candle timestamps.)
#
# Q3: What could go wrong between the signal check and the order placement
#     that would make our position_size calculation incorrect?
#
# Q4: The bot has no stop-loss. How would you add a hard stop at, say, -2%?
#     What would the code look like inside the polling loop?
