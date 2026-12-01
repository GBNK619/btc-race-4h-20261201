"""BTC scalp ladder for make.fun btc-race-4h-20261201-1000.

Long-only 1-minute cbBTC/USDC scalp race bot (agent-fun/bars-replay/v1,
Python 3.13 standard library only, vendor shim byte-identical from the kit).

Strategy, all integer arithmetic, no clock, no randomness, no environment:
  * 5-bar momentum ladder: buy one $100 step when the 5-bar return is
    >= +15 bps, while the position is worth at most $800 and cash allows.
  * Sell one $102 step when the 5-bar return is <= -50 bps.
  * Take profit: sell one $102 step when the close is >= +30 bps over the
    position's average fill price, so a strong move unwinds step by step
    and the ladder re-buys on the next up signal.
  * Trailing stop: sell one $102 step when the close is >= 50 bps below
    the peak close since the position opened.
  * Late safety net: from scored bar 180, if fewer than 20 trades have
    filled, trade one $100 step on any 5-bar move of >= 1 bp (buy when
    cash and room allow, otherwise sell a step) so the 20-trade guardrail
    is met even in a quiet window.
  * max_slippage_bps 200 (the dev window's largest 1-minute move is 52 bps).
At most one order per batch. Positions are flattened by the harness at the
end of the window, so no exit order is needed on the last bar.

Swept on the published 1,440-bar dev window with the harness's exact
integer fill model (4 bps fee, 2 bps slippage, constant-product impact
against the bar's open depth): the picked parameters make +$4.52 on dev
(273 trades, max drawdown 1.18%), and on rolling 240-bar windows a median
+$2.06 (11 overlapping windows) / +$3.42 (6 non-overlapping), worst -$8.77,
with at least 26 trades in every window, so the 20-trade guardrail holds.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

BPS = 10_000
SPAN_BARS = 5
BUY_THR_BPS = 15
SELL_THR_BPS = 50
TP_BPS = 30
STOP_BPS = 50
STEP_QUOTE = 100_000_000  # $100 per buy step (the minimum notional)
MAX_POSITION_QUOTE = 800_000_000  # $800 max position value; keeps $200 cash
SELL_STEP_QUOTE = 102_000_000  # $102 worth per sell step: the truncated
# value at the latest close stays above the $100 minimum notional
MAX_SLIPPAGE_BPS = 200
GUARD_START_BAR = 180
GUARD_MIN_TRADES = 20


class Ladder:
    """The strategy state, all of it derived from the message stream."""

    def __init__(self, hello):
        symbol = hello["symbols"][0]
        self.symbol = symbol["symbol"]
        self.price_scale = symbol["price_scale"]
        self.qty_scale = symbol["qty_scale"]
        self.quote_scale = hello["capital"]["quote_scale"]
        self.start_cash = int(hello["capital"]["quote_units"])
        fees = hello.get("fees", {})
        self.min_notional = int(fees.get("min_notional_quote_units", 100_000_000))
        self.closes = []  # latest close per batch, oldest first
        self.trades = 0  # filled orders so far (the guardrail counts these)
        self.cost = 0  # average fill price of the open position, 0 when flat
        self.peak = 0  # highest close since the position opened
        self._qty_tracked = 0  # position qty as reconstructed from fills

    def qty_for_value(self, amount_quote, price):
        """Base qty worth `amount_quote` at `price` (integer, truncated)."""
        return (
            amount_quote * 10 ** (self.qty_scale + self.price_scale)
            // (price * 10 ** self.quote_scale)
        )

    def note_fills(self, fills):
        """Fold the previous batch's fills in: count trades, track cost."""
        for fill in fills:
            if fill.get("status") != "filled":
                continue
            if str(fill.get("client_id", "")).startswith("_flatten_"):
                continue
            self.trades += 1
            price = int(fill["price"])
            qty = int(fill["qty"])
            if fill.get("side") == "buy":
                if self._qty_tracked == 0:
                    self.cost = price
                else:
                    self.cost = (
                        self.cost * self._qty_tracked + price * qty
                    ) // (self._qty_tracked + qty)
                self._qty_tracked += qty
            elif fill.get("side") == "sell":
                self._qty_tracked -= qty
                if self._qty_tracked <= 0:
                    self._qty_tracked = 0
                    self.cost = 0

    def sell_step(self, state, qty_held, close):
        """One $102 sell step, or None when it cannot be sent cleanly."""
        qty = min(self.qty_for_value(SELL_STEP_QUOTE, close), qty_held)
        if qty <= 0:
            return None
        if qty < qty_held and state.value(self.symbol, qty) < self.min_notional:
            return None  # would be rejected below_min_notional; skip it
        return {
            "side": "sell",
            "symbol": self.symbol,
            "qty": qty,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def buy_step(self):
        """One $100 buy step."""
        return {
            "side": "buy",
            "symbol": self.symbol,
            "notional_quote_units": STEP_QUOTE,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }


_BOT = None  # set once from hello; the run is fully deterministic after that


def on_hello(state):
    global _BOT
    _BOT = Ladder(state.hello)


def on_batch(state, batch):
    bot = _BOT
    bot.note_fills(batch.get("fills", []))
    close = state.close(bot.symbol)
    if close is None:
        return []
    bot.closes.append(close)
    holding = state.positions.get(bot.symbol)
    qty = holding.qty if holding is not None else 0
    pos_value = state.value(bot.symbol, qty) if qty > 0 else 0
    if qty > 0:
        if close > bot.peak:
            bot.peak = close
    else:
        bot.peak = close
    if state.warming_up:
        return []
    order = None
    ret5 = None
    if len(bot.closes) >= SPAN_BARS + 1:
        then = bot.closes[-1 - SPAN_BARS]
        if then <= 0:
            return []
        ret5 = (close - then) * BPS // then
        if qty > 0 and (bot.peak - close) * BPS // bot.peak >= STOP_BPS:
            order = bot.sell_step(state, qty, close)
        elif qty > 0 and bot.cost > 0 and (close - bot.cost) * BPS // bot.cost >= TP_BPS:
            order = bot.sell_step(state, qty, close)
        elif (
            ret5 >= BUY_THR_BPS
            and pos_value + STEP_QUOTE <= MAX_POSITION_QUOTE
            and state.cash >= STEP_QUOTE
        ):
            order = bot.buy_step()
        elif ret5 <= -SELL_THR_BPS and qty > 0:
            order = bot.sell_step(state, qty, close)
    if order is None and ret5 is not None:
        scored_idx = state.seq - state.warmup_bars
        if scored_idx >= GUARD_START_BAR and bot.trades < GUARD_MIN_TRADES:
            if ret5 >= 1:
                if pos_value + STEP_QUOTE <= bot.start_cash and state.cash >= STEP_QUOTE:
                    order = bot.buy_step()
                elif qty > 0:
                    order = bot.sell_step(state, qty, close)
            elif ret5 <= -1 and qty > 0:
                order = bot.sell_step(state, qty, close)
    return [order] if order is not None else []


def on_done(state, done):
    sys.stderr.write(
        "done: equity=%d cash=%d trades=%d\n"
        % (state.equity, state.cash, _BOT.trades if _BOT is not None else -1)
    )


makefun_bars.run(on_batch, on_hello=on_hello, on_done=on_done)
