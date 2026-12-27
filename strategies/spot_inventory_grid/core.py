"""Pure Decimal state machine for the spot inventory sell-first grid with LIFO buy-back stack.

Zero dependency on NautilusTrader so unit tests, replay, and live execution all
share the exact same pricing, sizing, regime, and ledger logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_CEILING, ROUND_DOWN, Decimal
from typing import Any

from nt_platform.runtime.order_sync import DesiredOrder
from strategies.spot_inventory_grid.config import SpotInventoryGridConfig

ZERO = Decimal("0")
ONE = Decimal("1")


def quantize_price(px: Decimal, tick_size: Decimal) -> Decimal:
    return (px / tick_size).to_integral_value(rounding=ROUND_DOWN) * tick_size


def quantize_qty_down(qty: Decimal, qty_step: Decimal) -> Decimal:
    return (qty / qty_step).to_integral_value(rounding=ROUND_DOWN) * qty_step


def quantize_qty_up(qty: Decimal, qty_step: Decimal) -> Decimal:
    return (qty / qty_step).to_integral_value(rounding=ROUND_CEILING) * qty_step


def next_sell_price(bid: Decimal, step: Decimal, tick_size: Decimal) -> Decimal:
    """Smallest grid multiple of `step` strictly greater than `bid`."""
    idx = (bid / step).to_integral_value(rounding=ROUND_DOWN)
    candidate = (idx + ONE) * step
    if candidate <= bid:
        candidate += step
    return quantize_price(candidate, tick_size)


def prev_buy_price(ask: Decimal, step: Decimal, tick_size: Decimal) -> Decimal:
    """Largest grid multiple of `step` strictly less than `ask`."""
    idx = (ask / step).to_integral_value(rounding=ROUND_DOWN)
    candidate = idx * step
    if candidate >= ask:
        candidate -= step
    return quantize_price(candidate, tick_size)


def last_sell_price(ceiling: Decimal, step: Decimal, tick_size: Decimal) -> Decimal:
    """Largest grid multiple of `step` less than or equal to `ceiling`."""
    idx = (ceiling / step).to_integral_value(rounding=ROUND_DOWN)
    return quantize_price(idx * step, tick_size)


@dataclass
class SoldLot:
    lot_id: str
    sell_price: Decimal
    qty: Decimal
    remaining_qty: Decimal
    ts: str

    def to_dict(self) -> dict[str, str]:
        return {
            "lot_id": self.lot_id,
            "sell_price": str(self.sell_price),
            "qty": str(self.qty),
            "remaining_qty": str(self.remaining_qty),
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SoldLot":
        return cls(
            lot_id=str(data["lot_id"]),
            sell_price=Decimal(str(data["sell_price"])),
            qty=Decimal(str(data["qty"])),
            remaining_qty=Decimal(str(data["remaining_qty"])),
            ts=str(data["ts"]),
        )


class SpotInventoryGridCore:
    """Stateful sell-first inventory grid with daily rip-regime expansion and LIFO buy-back."""

    def __init__(self, config: SpotInventoryGridConfig) -> None:
        self.cfg = config
        self.p0: Decimal | None = (
            quantize_price(config.p0, config.tick_size) if config.p0 is not None else None
        )
        self.budget_base_remain: Decimal = config.budget_base
        self.budget_quote_remain: Decimal = config.budget_quote
        self.day_key: str | None = None
        self.day_open: Decimal | None = None
        self.day_high: Decimal | None = None
        self.lot_stack: list[SoldLot] = []
        self._lot_seq: int = 0
        self.completed: bool = False
        self.realized_grid_pnl: Decimal = ZERO
        self.total_sold_qty: Decimal = ZERO
        self.total_bought_qty: Decimal = ZERO
        self.sell_fills: int = 0
        self.buy_fills: int = 0
        self.fees_by_asset: dict[str, Decimal] = {}
        self.fills: list[dict[str, Any]] = []
        self.processed_fill_ids: set[str] = set()

    def ensure_p0(self, ref_price: Decimal) -> Decimal:
        if self.p0 is None:
            self.p0 = quantize_price(ref_price, self.cfg.tick_size)
        return self.p0

    def touch_day(self, ts: datetime, open_px: Decimal, high_px: Decimal) -> None:
        ts_utc = ts.astimezone(timezone.utc) if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        key = ts_utc.strftime("%Y-%m-%d")
        if self.day_key != key:
            self.day_key = key
            self.day_open = open_px
            self.day_high = high_px
        else:
            if self.day_open is None:
                self.day_open = open_px
            self.day_high = high_px if self.day_high is None else max(self.day_high, high_px)

    def day_up(self) -> Decimal:
        if self.day_open is None or self.day_high is None:
            return ZERO
        diff = self.day_high - self.day_open
        return diff if diff > ZERO else ZERO

    def regime(self) -> tuple[Decimal, Decimal]:
        """Return `(ceiling, step)` for current UTC day."""
        if self.p0 is None:
            return (ZERO, self.cfg.step)
        up = self.day_up()
        if up >= self.cfg.rip_day_up:
            ceiling = quantize_price(self.p0 + self.cfg.sell_out_span + up, self.cfg.tick_size)
            return (ceiling, self.cfg.rip_step)
        ceiling = quantize_price(self.p0 + self.cfg.sell_out_span, self.cfg.tick_size)
        return (ceiling, self.cfg.step)

    def compute_desired_orders(
        self,
        bid: Decimal,
        ask: Decimal,
        *,
        exchange_avail_base: Decimal | None = None,
        exchange_avail_quote: Decimal | None = None,
        paused_sell: bool = False,
        paused_buy: bool = False,
    ) -> list[DesiredOrder]:
        if self.p0 is None or self.completed:
            return []

        cfg = self.cfg
        ceiling, step = self.regime()
        last_px = last_sell_price(ceiling, step, cfg.tick_size)

        avail_base = (
            min(self.budget_base_remain, exchange_avail_base)
            if exchange_avail_base is not None
            else self.budget_base_remain
        )
        avail_base = max(ZERO, avail_base)

        avail_quote = (
            min(self.budget_quote_remain, exchange_avail_quote)
            if exchange_avail_quote is not None
            else self.budget_quote_remain
        )
        avail_quote = max(ZERO, avail_quote)

        desired: list[DesiredOrder] = []

        # --- Sell ladder (multi-level, above high-water LIFO stack top & min_sell_price) ---
        if not paused_sell and avail_base >= cfg.min_qty:
            first_px = next_sell_price(bid, step, cfg.tick_size)
            if cfg.min_sell_price is not None:
                floor_px = quantize_price(cfg.min_sell_price, cfg.tick_size)
                if floor_px < cfg.min_sell_price:
                    floor_px += cfg.tick_size
                if floor_px > first_px:
                    first_px = floor_px
            if self.lot_stack:
                stack_top = max(lot.sell_price for lot in self.lot_stack)
                gate = quantize_price(stack_top + step, cfg.tick_size)
                if gate > first_px:
                    first_px = gate
            # Guarantee strictly > bid for post-only
            if first_px <= bid:
                first_px = next_sell_price(bid, step, cfg.tick_size)

            if first_px <= last_px:
                n_total = int(((last_px - first_px) / step).to_integral_value(rounding=ROUND_DOWN)) + 1
                max_levels = min(cfg.max_sell_levels, n_total)
                rem = avail_base
                for k in range(max_levels):
                    px = quantize_price(first_px + step * Decimal(k), cfg.tick_size)
                    if px > last_px or rem < cfg.min_qty:
                        break
                    steps_left = n_total - k
                    raw_qty = rem / Decimal(max(steps_left, 1))
                    qty = quantize_qty_down(raw_qty, cfg.qty_step)
                    if qty * px < cfg.min_notional:
                        qty = quantize_qty_up(cfg.min_notional / px, cfg.qty_step)
                    if qty < cfg.min_qty:
                        qty = cfg.min_qty

                    # Dust merge: avoid stranding unplaceable residual on the next level.
                    rem_after = rem - qty
                    next_px = px + step
                    if rem_after < cfg.min_qty or (
                        next_px <= last_px and rem_after * next_px < cfg.min_notional
                    ):
                        qty = quantize_qty_down(rem, cfg.qty_step)
                    else:
                        max_q = quantize_qty_down(rem, cfg.qty_step)
                        if qty > max_q:
                            qty = max_q

                    if qty < cfg.min_qty or qty * px < cfg.min_notional:
                        break
                    desired.append(DesiredOrder(side="SELL", price=px, qty=qty, tag=f"SELL:{px}"))
                    rem -= qty

        # --- Buy-back ladder (LIFO stack, strictly < ask, stepped apart) ---
        if (
            not paused_buy
            and cfg.max_buy_levels > 0
            and self.lot_stack
            and avail_quote >= cfg.min_notional
        ):
            rem_quote = avail_quote
            prev_buy_px: Decimal | None = None
            buy_count = 0
            for lot in reversed(self.lot_stack):
                if buy_count >= cfg.max_buy_levels:
                    break
                target_px = quantize_price(lot.sell_price - step, cfg.tick_size)
                if target_px >= ask:
                    target_px = prev_buy_price(ask, step, cfg.tick_size)
                if prev_buy_px is not None and target_px >= prev_buy_px:
                    target_px = quantize_price(prev_buy_px - step, cfg.tick_size)
                if target_px <= ZERO:
                    break

                qty = quantize_qty_down(lot.remaining_qty, cfg.qty_step)
                if qty < cfg.min_qty or qty * target_px < cfg.min_notional:
                    continue
                cost = qty * target_px * (ONE + cfg.maker_fee)
                if cost > rem_quote:
                    # Partial affordability: wait until more quote is available.
                    continue

                desired.append(
                    DesiredOrder(
                        side="BUY",
                        price=target_px,
                        qty=qty,
                        tag=f"BUY:{lot.lot_id}",
                        lot_id=lot.lot_id,
                    )
                )
                rem_quote -= cost
                prev_buy_px = target_px
                buy_count += 1

        return desired

    def apply_fill(
        self,
        *,
        fill_id: str,
        side: str,
        price: Decimal,
        qty: Decimal,
        fee: Decimal = ZERO,
        fee_asset: str | None = None,
        ts: str,
        lot_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Apply an incremental fill idempotently. Returns fill record dict or None if duplicate."""
        if fill_id in self.processed_fill_ids:
            return None
        side_u = side.upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError(f"Unsupported fill side: {side!r}")
        if qty <= ZERO:
            return None

        self.processed_fill_ids.add(fill_id)
        ceiling, step = self.regime()
        resolved_fee_asset = (fee_asset or self.cfg.quote_asset).upper()
        if fee != ZERO:
            self.fees_by_asset[resolved_fee_asset] = (
                self.fees_by_asset.get(resolved_fee_asset, ZERO) + fee
            )
        fee_in_quote = fee if resolved_fee_asset == self.cfg.quote_asset.upper() else ZERO
        fee_in_base = fee if resolved_fee_asset == self.cfg.base_asset.upper() else ZERO
        pnl_delta = ZERO

        if side_u == "SELL":
            self.budget_base_remain = max(ZERO, self.budget_base_remain - qty - fee_in_base)
            self.budget_quote_remain = max(ZERO, self.budget_quote_remain + qty * price - fee_in_quote)
            self.total_sold_qty += qty
            self.sell_fills += 1
            self._lot_seq += 1
            new_lot_id = f"L{self._lot_seq:06d}"
            self.lot_stack.append(
                SoldLot(
                    lot_id=new_lot_id,
                    sell_price=price,
                    qty=qty,
                    remaining_qty=qty,
                    ts=ts,
                )
            )
            matched_lot_id: str | None = new_lot_id
            if self.budget_base_remain < self.cfg.min_qty:
                self.completed = True
        else:
            self.budget_base_remain = max(ZERO, self.budget_base_remain + qty - fee_in_base)
            self.budget_quote_remain = max(ZERO, self.budget_quote_remain - (qty * price + fee_in_quote))
            self.total_bought_qty += qty
            self.buy_fills += 1
            matched_lot_id = lot_id
            remaining_to_close = qty

            # Prefer explicit lot_id match first, then fall back to LIFO top of stack.
            if lot_id:
                for idx, lot in enumerate(self.lot_stack):
                    if lot.lot_id == lot_id:
                        take = min(remaining_to_close, lot.remaining_qty)
                        lot.remaining_qty -= take
                        remaining_to_close -= take
                        pnl_delta += (lot.sell_price - price) * take - fee_in_quote
                        if lot.remaining_qty < self.cfg.qty_step:
                            self.lot_stack.pop(idx)
                        break

            while remaining_to_close > ZERO and self.lot_stack:
                top = self.lot_stack[-1]
                take = min(remaining_to_close, top.remaining_qty)
                top.remaining_qty -= take
                remaining_to_close -= take
                pnl_delta += (top.sell_price - price) * take
                if matched_lot_id is None:
                    matched_lot_id = top.lot_id
                if top.remaining_qty < self.cfg.qty_step:
                    self.lot_stack.pop()

            self.realized_grid_pnl += pnl_delta

        record = {
            "fill_id": fill_id,
            "ts": ts,
            "side": side_u,
            "price": str(price),
            "qty": str(qty),
            "fee": str(fee),
            "fee_asset": resolved_fee_asset,
            "lot_id": matched_lot_id,
            "grid_pnl_delta": str(pnl_delta),
            "base_remain": str(self.budget_base_remain),
            "quote_remain": str(self.budget_quote_remain),
            "ceiling": str(ceiling),
            "step": str(step),
            "open_lots": len(self.lot_stack),
            "completed": self.completed,
        }
        self.fills.append(record)
        return record

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "p0": str(self.p0) if self.p0 is not None else None,
            "budget_base_remain": str(self.budget_base_remain),
            "budget_quote_remain": str(self.budget_quote_remain),
            "day_key": self.day_key,
            "day_open": str(self.day_open) if self.day_open is not None else None,
            "day_high": str(self.day_high) if self.day_high is not None else None,
            "lot_stack": [lot.to_dict() for lot in self.lot_stack],
            "lot_seq": self._lot_seq,
            "completed": self.completed,
            "realized_grid_pnl": str(self.realized_grid_pnl),
            "total_sold_qty": str(self.total_sold_qty),
            "total_bought_qty": str(self.total_bought_qty),
            "sell_fills": self.sell_fills,
            "buy_fills": self.buy_fills,
            "fees_by_asset": {k: str(v) for k, v in self.fees_by_asset.items()},
        }

    def load_state_dict(self, data: dict[str, Any], fill_ids: set[str] | None = None) -> None:
        self.p0 = Decimal(str(data["p0"])) if data.get("p0") is not None else self.p0
        self.budget_base_remain = Decimal(str(data.get("budget_base_remain", self.budget_base_remain)))
        self.budget_quote_remain = Decimal(str(data.get("budget_quote_remain", self.budget_quote_remain)))
        self.day_key = data.get("day_key")
        self.day_open = Decimal(str(data["day_open"])) if data.get("day_open") is not None else None
        self.day_high = Decimal(str(data["day_high"])) if data.get("day_high") is not None else None
        self.lot_stack = [SoldLot.from_dict(item) for item in data.get("lot_stack", [])]
        self._lot_seq = int(data.get("lot_seq", 0))
        self.completed = bool(data.get("completed", False))
        self.realized_grid_pnl = Decimal(str(data.get("realized_grid_pnl", "0")))
        self.total_sold_qty = Decimal(str(data.get("total_sold_qty", "0")))
        self.total_bought_qty = Decimal(str(data.get("total_bought_qty", "0")))
        self.sell_fills = int(data.get("sell_fills", 0))
        self.buy_fills = int(data.get("buy_fills", 0))
        raw_fees = data.get("fees_by_asset") or {}
        self.fees_by_asset = {str(k).upper(): Decimal(str(v)) for k, v in raw_fees.items()}
        if fill_ids:
            self.processed_fill_ids.update(fill_ids)

    def snapshot(self, mark_price: Decimal | None = None) -> dict[str, Any]:
        ceiling, step = self.regime()
        equity = (
            self.budget_base_remain * mark_price + self.budget_quote_remain
            if mark_price is not None
            else None
        )
        return {
            "strategy_id": self.cfg.strategy_id,
            "instrument_id": self.cfg.instrument_id,
            "p0": str(self.p0) if self.p0 is not None else None,
            "day_key": self.day_key,
            "day_open": str(self.day_open) if self.day_open is not None else None,
            "day_high": str(self.day_high) if self.day_high is not None else None,
            "day_up": str(self.day_up()),
            "ceiling": str(ceiling),
            "step": str(step),
            "budget_base_remain": str(self.budget_base_remain),
            "budget_quote_remain": str(self.budget_quote_remain),
            "mark_price": str(mark_price) if mark_price is not None else None,
            "equity": str(equity) if equity is not None else None,
            "open_lots": len(self.lot_stack),
            "lot_stack_top": self.lot_stack[-1].to_dict() if self.lot_stack else None,
            "realized_grid_pnl": str(self.realized_grid_pnl),
            "sell_fills": self.sell_fills,
            "buy_fills": self.buy_fills,
            "total_sold_qty": str(self.total_sold_qty),
            "total_bought_qty": str(self.total_bought_qty),
            "fees_by_asset": {k: str(v) for k, v in self.fees_by_asset.items()},
            "completed": self.completed,
        }
