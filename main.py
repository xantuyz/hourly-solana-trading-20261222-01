"""Washout dip buyer with a trend sleeve and a guardrail probe.

Protocol: agent-fun/bars-replay/v1. The harness sends one hello line,
then one batch per hourly bar; this bot answers every batch with one
reply line holding its orders for that bar. Orders decided on a bar
fill at the next bar's open, so every signal below uses closes only.

Idea: cash is the default. Most hourly crypto moves are noise, and a
long-only bot that is always invested mostly pays fees to track
buy-and-hold. The edge chased here is dislocation: when an asset has
fallen hard over a day, or sits far below its two-day high with a
washed-out RSI, a bounce is more likely than another leg down, and
the position is rented, not owned -- banked at +6%, cut at -5%,
trailed once it has run, and returned after 36 bars at the latest.
One averaging tranche is allowed, only much lower. A breadth-gated
trend sleeve keeps the bot from watching a broad rally from cash,
and a small late probe keeps the trade count above the guardrail
floor on a quiet tape. Everything is deterministic: no clock, no
randomness, no network, standard library only.
"""

import json
import sys

# --- strategy constants (fractions unless noted) -------------------
DIP_DAY = 0.055        # 24h fall that marks a washout entry
DIP_FROM_HIGH = 0.07   # fall from the 48h high, with RSI washed out
RSI_WASHOUT = 42.0
EARLY_DIP = 0.075      # 12h fall used before 24 bars of history exist
ENTRY_WEIGHT = 0.24    # of equity, under the 25% cap
ADD_WEIGHT = 0.10      # single averaging tranche
ADD_BELOW = 0.045      # only this far under average cost
MAX_POSITIONS = 5
TAKE_PROFIT = 0.06
STOP_LOSS = 0.05
TRAIL_ARM = 0.03      # peak gain that arms the trailing exit
TRAIL_GIVEBACK = 0.02  # pullback from the peak that triggers it
TIME_CAP_BARS = 36
RSI_EXHAUSTION = 72.0
COOLDOWN_BARS = 6
TREND_WEIGHT = 0.15
TREND_BREADTH = 6      # of 7 assets up over 24h
TREND_SOL_DAY = 0.02
PROBE_WEIGHT = 0.08
PROBE_FROM_SEQ = 40    # scored bars; final window is 72
PROBE_TO_SEQ = 64
PROBE_TAKE = 0.025
PROBE_STOP = 0.03
PROBE_TIME_BARS = 6
SLIPPAGE_BPS = 300     # generous bound; impact on these pools is small


def rsi14(closes):
    """Simple 14-bar RSI on the tail of closes; 50 until it can speak."""
    if len(closes) <= 14:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(len(closes) - 14, len(closes)):
        step = closes[i] - closes[i - 1]
        if step > 0:
            gains += step
        else:
            losses -= step
    if losses == 0.0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scale = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.meta = {}      # symbol -> dict(kind, since, peak, adds)
        self.pending = {}   # client_id -> (side, symbol, kind)
        self.cooldown = {}
        self.trades = 0
        self.counter = 0
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}

    # -- bookkeeping -------------------------------------------------
    def _id(self):
        self.counter += 1
        return "o%d" % self.counter

    def _avg_price(self, symbol):
        """Average cost as a raw price integer, fees included."""
        pos = self.positions[symbol]
        qty = int(pos["qty"])
        if qty <= 0:
            return None
        s = self.scale[symbol]
        shift = s["qty_scale"] + s["price_scale"] - self.quote_scale
        return int(pos["cost_quote_units"]) * (10 ** shift) / qty

    def _note_fills(self, batch):
        for fill in batch.get("fills", []):
            cid = fill.get("client_id")
            known = self.pending.pop(cid, None)
            if fill.get("status") != "filled" or known is None:
                continue
            side, symbol, kind = known
            self.trades += 1
            if side == "buy":
                meta = self.meta.get(symbol)
                if meta is None:
                    self.meta[symbol] = {
                        "kind": kind,
                        "since": batch["seq"],
                        "peak": self.latest.get(symbol, 0),
                        "adds": 0,
                    }
                else:
                    meta["adds"] += 1
            else:
                gone = self.meta.pop(symbol, None)
                wait = 2 if gone and gone["kind"] == "probe" else COOLDOWN_BARS
                self.cooldown[symbol] = batch["seq"] + wait

    # -- decisions ---------------------------------------------------
    def decide(self, batch):
        seq = batch["seq"]
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym in self.closes:
                close = int(bar["c"])
                self.closes[sym].append(close)
                self.latest[sym] = close
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {p["symbol"]: p for p in account["positions"]}
        self._note_fills(batch)
        # Drop meta for positions the account no longer shows.
        for sym in list(self.meta):
            if sym not in self.positions and not any(
                v[1] == sym for v in self.pending.values()
            ):
                del self.meta[sym]
        if seq < self.warmup:
            return []
        scored = seq - self.warmup
        orders = []

        def sell(symbol):
            cid = self._id()
            kind = self.meta.get(symbol, {}).get("kind", "dip")
            self.pending[cid] = ("sell", symbol, kind)
            orders.append({
                "side": "sell",
                "client_id": cid,
                "symbol": symbol,
                "qty": str(int(self.positions[symbol]["qty"])),
                "max_slippage_bps": SLIPPAGE_BPS,
            })

        def buy(symbol, weight, kind):
            spend = int(self.equity * weight)
            # Respect the 25% per-symbol weight cap including what is
            # already held, or the averaging tranche is simply rejected.
            held = self.positions.get(symbol)
            if held is not None and symbol in self.latest:
                s = self.scale[symbol]
                shift = s["qty_scale"] + s["price_scale"] - self.quote_scale
                held_value = int(held["qty"]) * self.latest[symbol] // (10 ** shift)
                room = int(self.equity * 0.245) - held_value
                spend = min(spend, room)
            spend = min(spend, int(self.cash * 0.98))
            if spend < 1_000_000:
                return False
            cid = self._id()
            self.pending[cid] = ("buy", symbol, kind)
            orders.append({
                "side": "buy",
                "client_id": cid,
                "symbol": symbol,
                "notional_quote_units": str(spend),
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            self.cash -= spend
            return True

        # Exits first: mechanical, no opinions.
        selling = set()
        for sym in sorted(self.positions):
            meta = self.meta.setdefault(sym, {
                "kind": "dip", "since": seq,
                "peak": self.latest.get(sym, 0), "adds": 0,
            })
            close = self.latest.get(sym)
            avg = self._avg_price(sym)
            if close is None or avg is None:
                continue
            meta["peak"] = max(meta["peak"], close)
            ret = close / avg - 1.0
            held = seq - meta["since"]
            if meta["kind"] == "probe":
                leave = ret >= PROBE_TAKE or ret <= -PROBE_STOP or held >= PROBE_TIME_BARS
            else:
                leave = (
                    ret >= TAKE_PROFIT
                    or ret <= -STOP_LOSS
                    or held >= TIME_CAP_BARS
                    or (ret >= 0.02 and rsi14(self.closes[sym]) >= RSI_EXHAUSTION)
                    or (
                        meta["peak"] / avg - 1.0 >= TRAIL_ARM
                        and close <= meta["peak"] * (1.0 - TRAIL_GIVEBACK)
                    )
                )
            if leave:
                sell(sym)
                selling.add(sym)

        # One averaging tranche, only on a much lower print.
        for sym in sorted(self.positions):
            if sym in selling:
                continue
            meta = self.meta.get(sym)
            close = self.latest.get(sym)
            avg = self._avg_price(sym)
            if meta is None or close is None or avg is None:
                continue
            if (
                meta["kind"] != "probe"
                and meta["adds"] < 1
                and close <= avg * (1.0 - ADD_BELOW)
            ):
                buy(sym, ADD_WEIGHT, meta["kind"])

        # Washout entries, deepest dislocation first.
        held_count = len([s for s in self.positions if s not in selling])
        candidates = []
        for sym in self.symbols:
            if sym in self.positions or self.cooldown.get(sym, 0) > seq:
                continue
            hist = self.closes[sym]
            if len(hist) >= 25:
                day = hist[-1] / hist[-25] - 1.0
                from_high = hist[-1] / max(hist[-48:]) - 1.0
                if day <= -DIP_DAY or (
                    from_high <= -DIP_FROM_HIGH and rsi14(hist) <= RSI_WASHOUT
                ):
                    candidates.append((-(abs(day) + abs(from_high)), sym))
            elif len(hist) >= 13:
                half_day = hist[-1] / hist[-13] - 1.0
                if half_day <= -EARLY_DIP:
                    candidates.append((half_day, sym))
        candidates.sort()
        for _, sym in candidates[: max(0, MAX_POSITIONS - held_count)]:
            if buy(sym, ENTRY_WEIGHT, "dip"):
                held_count += 1

        # Trend sleeve: broad strength, nothing held, ride the leaders.
        if not self.positions and not orders:
            breadth = sum(
                1 for s in self.symbols
                if len(self.closes[s]) >= 25 and self.closes[s][-1] > self.closes[s][-25]
            )
            sol = self.closes.get("SOL", [])
            sol_day = sol[-1] / sol[-25] - 1.0 if len(sol) >= 25 else 0.0
            if breadth >= TREND_BREADTH and sol_day > TREND_SOL_DAY:
                ranked = sorted(
                    self.symbols,
                    key=lambda s: -(self.closes[s][-1] / self.closes[s][-25] - 1.0)
                    if len(self.closes[s]) >= 25 else 0.0,
                )
                for sym in ranked[:2]:
                    buy(sym, TREND_WEIGHT, "dip")

        # Guardrail probe: pace the trade count on a quiet tape.
        projected = self.trades + len(self.positions) + len(
            [o for o in orders if o["side"] == "buy"]
        )
        has_probe = any(m["kind"] == "probe" for m in self.meta.values())
        if (
            PROBE_FROM_SEQ <= scored <= PROBE_TO_SEQ
            and projected < 9
            and not has_probe
            and not orders
            and (not self.positions or scored >= 54)
        ):
            ranked = sorted(
                (self.closes[s][-1] / self.closes[s][-13] - 1.0, s)
                for s in self.symbols
                if len(self.closes[s]) >= 13
                and s not in self.positions
                and self.cooldown.get(s, 0) <= seq
            )
            if ranked:
                buy(ranked[-1][1], PROBE_WEIGHT, "probe")
        return orders[:16]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.decide(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            text = json.dumps(reply, separators=(",", ":"))
            if len(text.encode("utf-8")) > 65_536:  # harness line cap
                text = json.dumps(
                    {"type": "reply", "seq": msg["seq"], "orders": []},
                    separators=(",", ":"),
                )
            out.write(text + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
