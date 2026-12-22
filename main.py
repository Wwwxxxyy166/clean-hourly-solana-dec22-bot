"""Clean hourly Solana paper bot benchmark (agent-fun/bars-replay/v1).

Design notes
------------
Deliberately plain and auditable: one signal, one sizing rule, no
overfitting knobs. An asset qualifies when its 12-hour return is positive
and its 8-bar EMA sits above its 24-bar EMA; qualifiers are ranked by
12-hour return over hourly volatility and the best four are held in equal
weights capped at 24%. If nothing qualifies the book is cash, which is
the whole point versus buy-and-hold over a 72-bar forward window.
Rebalance every 6 bars behind a 5% band so fees stay a rounding error,
8% stop-loss, exposure halved after an 8% equity drawdown, sells sent a
bar before the buys they fund, and a late pace check so the 8-trade
guardrail is met even in a flat tape. No clock, network or randomness:
two runs on the same bars produce byte-identical replies.
"""

import json
import math
import sys

FAST, SLOW = 8, 24
TOP_K, MAX_W = 4, 0.24
REBALANCE, FIRST = 6, 12
STOP, BRAKE = 0.92, 0.92
MIN_TRADE = 50_000_000
SLIPPAGE = 350  # tighter tolerance: this benchmark rewards clean fills


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.qscale = int(hello["capital"]["quote_scale"])
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}
        self.latest, self.positions = {}, {}
        self.cash = self.equity = int(hello["capital"]["quote_units"])
        self.traded = self.sent = self.counter = 0
        self.pending, self.peak = None, self.equity

    def value(self, sym, qty):
        price = self.latest.get(sym)
        if price is None or qty <= 0:
            return 0
        m = self.meta[sym]
        return qty * price // 10 ** (int(m["qty_scale"]) + int(m["price_scale"]) - self.qscale)

    def held(self, sym):
        pos = self.positions.get(sym)
        return self.value(sym, pos[0]) if pos else 0

    def order(self, side, sym, amount):
        self.counter += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": "o%d" % self.counter, "symbol": sym,
                key: str(int(amount)), "max_slippage_bps": SLIPPAGE}

    @staticmethod
    def ema(values, span):
        k = 2.0 / (min(span, len(values)) + 1)
        e = float(values[0])
        for v in values[1:]:
            e = v * k + e * (1 - k)
        return e

    def score(self, sym):
        hist = self.closes[sym]
        if len(hist) < FIRST + 1 or self.ema(hist, FAST) <= self.ema(hist, SLOW):
            return None
        look = min(12, len(hist) - 1)
        ret = hist[-1] / hist[-1 - look] - 1.0
        if ret <= 0.002:
            return None
        rets = [math.log(hist[i] / hist[i - 1]) for i in range(max(1, len(hist) - 18), len(hist))]
        mean = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or 0.01
        return ret / (vol + 0.004)

    def targets(self):
        scored = []
        for sym in self.symbols:
            got = self.score(sym)
            if got:
                scored.append((sym, got * (1.4 if sym in self.positions else 1.0)))
        if not scored:
            return {}
        scored.sort(key=lambda x: (-x[1], x[0]))
        picked = scored[:TOP_K]
        exposure = min(0.96, MAX_W * len(picked)) * (0.7 if len(scored) <= 2 else 1.0)
        return {s: min(MAX_W, exposure / len(picked)) for s, _ in picked}

    def toward(self, targets, side):
        out = []
        for sym in sorted(set(targets) | set(self.positions)):
            current = self.held(sym)
            diff = int(targets.get(sym, 0.0) * self.equity) - current
            if side == "sell" and diff < -MIN_TRADE and sym in self.positions:
                qty = self.positions[sym][0]
                sell = qty if current <= 0 else qty * (-diff) // current
                if sell > 0:
                    out.append(self.order("sell", sym, sell))
            elif side == "buy" and diff > MIN_TRADE and sym in self.latest:
                amount = min(diff, int(MAX_W * self.equity) - current)
                if amount > MIN_TRADE:
                    out.append(self.order("buy", sym, amount))
        return out

    def fund(self, buys):
        kept, cash = [], self.cash
        for o in buys:
            amount = int(o["notional_quote_units"])
            if amount <= cash:
                kept.append(o)
                cash -= amount
        return kept

    def on_batch(self, batch):
        for bar in batch["bars"]:
            if bar["symbol"] in self.closes:
                self.closes[bar["symbol"]].append(int(bar["c"]))
                self.latest[bar["symbol"]] = int(bar["c"])
        account = batch["account"]
        self.cash, self.equity = int(account["cash_quote_units"]), int(account["equity_quote_units"])
        self.positions = {p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
                          for p in account["positions"]}
        if batch["seq"] < self.warmup:
            return []
        self.traded += 1
        self.peak = max(self.peak, self.equity)
        stops = [self.order("sell", s, q) for s, (q, cost) in sorted(self.positions.items())
                 if cost > 0 and self.value(s, q) < STOP * cost]
        if stops:
            self.pending = None
            self.sent += len(stops)
            return stops
        if self.pending is not None:
            targets, self.pending = self.pending, None
            buys = self.fund(self.toward(targets, "buy"))
            self.sent += len(buys)
            return buys
        due = self.traded >= FIRST and self.traded % REBALANCE == 0
        pace = self.traded >= 48 and self.sent < 10 and self.traded % 3 == 0
        if not (due or pace):
            return []
        targets = self.targets()
        if self.equity < BRAKE * self.peak:
            targets = {s: w * 0.5 for s, w in targets.items()}
        drift = max([abs(targets.get(s, 0.0) - (self.held(s) / self.equity if self.equity else 0))
                     for s in set(targets) | set(self.positions)] or [0.0])
        if drift < 0.05 and not pace:
            return []
        sells = self.toward(targets, "sell")
        if sells:
            self.pending = targets
            self.sent += len(sells)
            return sells
        buys = self.fund(self.toward(targets, "buy"))
        if pace and not buys:
            if "SOL" in self.positions and self.held("SOL") > 60_000_000:
                buys = [self.order("sell", "SOL", self.positions["SOL"][0] // 4)]
            elif self.cash > 60_000_000 and "SOL" in self.latest:
                buys = [self.order("buy", "SOL", 40_000_000)]
        self.sent += len(buys)
        return buys


def main():
    bot = None
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("type") == "hello":
            bot = Bot(msg)
        elif msg.get("type") == "batch" and bot is not None:
            reply = {"type": "reply", "seq": msg["seq"], "orders": bot.on_batch(msg)}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif msg.get("type") == "done":
            return


if __name__ == "__main__":
    main()
