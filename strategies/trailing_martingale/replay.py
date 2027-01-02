"""Bar replay for the trailing martingale. Not the Passivbot rust matcher.

A resting buy fills when the bar low reaches it; a resting sell fills when
the bar high reaches it. A market order fills at the bar close. At most one
entry and one close are eligible, using the orders computed on the previous
bar.
"""

from __future__ import annotations

from datetime import datetime

from strategies.trailing_martingale.core import OrderIntent, TrailingMartingaleCore


def replay(core: TrailingMartingaleCore, bars: list[tuple[datetime, float, float, float, float]]) -> list[dict]:
    fills: list[dict] = []
    resting: list[OrderIntent] = []
    for ts, _open, high, low, close in bars:
        ts_ms = int(ts.timestamp() * 1000)
        for intent in resting:
            filled = False
            if intent.market:
                px = close
                filled = True
            elif intent.side == "BUY" and low <= intent.price:
                px = intent.price
                filled = True
            elif intent.side == "SELL" and high >= intent.price:
                px = intent.price
                filled = True
            else:
                px = 0.0
            if not filled:
                continue
            signed = intent.qty if intent.side == "BUY" else -intent.qty
            core.apply_fill(signed, px, ts_ms)
            fills.append({"ts": ts.isoformat(), "side": intent.side, "price": px, "qty": intent.qty, "tag": intent.tag})
        core.ingest_bar(ts, high, low, close)
        resting = core.compute_orders(close, close, ts_ms)
    return fills
