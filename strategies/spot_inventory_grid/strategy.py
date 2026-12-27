"""Thin NautilusTrader v1.231.0 Strategy adapter for spot_inventory_grid.

All grid pricing, LIFO lot-stack, and regime logic lives in `core.py`.
Order diffing, two-phase cancel-replace, and post-only backoff live in
`nt_platform.runtime.order_sync.OrderSyncEngine`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar as NTBar
from nautilus_trader.model.data import BarSpecification, BarType, QuoteTick
from nautilus_trader.model.enums import (
    AggregationSource,
    BarAggregation,
    OrderSide,
    PriceType,
    TimeInForce,
)
from nautilus_trader.model.events import (
    OrderAccepted,
    OrderCanceled,
    OrderDenied,
    OrderExpired,
    OrderFilled,
    OrderRejected,
)
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from nt_platform.runtime.order_sync import ActiveOrderView, OrderSideStr, OrderSyncEngine
from nt_platform.runtime.state import StatePublisher, utc_now_iso
from nt_platform.runtime.store import SQLiteStore
from strategies.spot_inventory_grid.config import SpotInventoryGridConfig
from strategies.spot_inventory_grid.core import ZERO, SpotInventoryGridCore

_POST_ONLY_REJECT_TOKENS = (
    "post only",
    "post-only",
    "post_only",
    "limit_maker",
    "would immediately match",
    "maker",
)


def _ns_to_dt(ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)


def _is_post_only_reject(reason: str) -> bool:
    low = (reason or "").lower()
    return any(tok in low for tok in _POST_ONLY_REJECT_TOKENS)


def _lot_id_from_tags(tags: list[str] | None) -> str | None:
    if not tags:
        return None
    for tag in tags:
        if tag.startswith("BUY:"):
            val = tag[4:].strip()
            return val or None
    return None


class SpotInventoryGridNautilusConfig(StrategyConfig, frozen=True):
    config_path: str
    data_dir: str
    env_name: str = "testnet"
    heartbeat_secs: int = 5
    dry_run: bool = False
    is_backtest: bool = False


class SpotInventoryGridStrategy(Strategy):
    """Runs `SpotInventoryGridCore` identically in backtest and live Spot trading."""

    def __init__(self, config: SpotInventoryGridNautilusConfig) -> None:
        super().__init__(config)
        self._cfg_path = Path(config.config_path)
        self.grid_cfg = SpotInventoryGridConfig.model_validate_json(
            self._cfg_path.read_text(encoding="utf-8")
        )
        self._env_name = config.env_name
        self._dry_run = config.dry_run
        self._is_backtest = config.is_backtest
        self._heartbeat_secs = max(1, int(config.heartbeat_secs))

        self.instrument_id = InstrumentId.from_str(self.grid_cfg.instrument_id)
        self.core = SpotInventoryGridCore(self.grid_cfg)
        self.order_sync = OrderSyncEngine(
            initial_backoff_ms=self.grid_cfg.post_only_reject_backoff_ms,
            max_backoff_ms=self.grid_cfg.max_reject_backoff_ms,
        )
        self.publisher = StatePublisher(config.data_dir)
        self.store = SQLiteStore(self.publisher.db_path)

        self._instrument = None
        self._bar_1m_type: BarType | None = None
        self._last_bid: Decimal | None = None
        self._last_ask: Decimal | None = None
        self._last_px: Decimal | None = None
        self._pending_cancel: set[str] = set()
        self._pending_submit: dict[str, OrderSideStr] = {}
        self._order_lot_id: dict[str, str | None] = {}
        self._stopping: bool = False
        self._state_key = f"core:{self.grid_cfg.strategy_id}"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def on_start(self) -> None:
        self._instrument = self.cache.instrument(self.instrument_id)
        if self._instrument is None:
            raise RuntimeError(f"Instrument {self.instrument_id} not found in cache")

        # Restore persisted core state & processed fill IDs
        saved = self.store.load_state(self._state_key)
        if isinstance(saved, dict):
            fill_ids = self.store.load_fill_ids(self.grid_cfg.strategy_id)
            self.core.load_state_dict(saved, fill_ids=fill_ids)
            self.log.info(
                f"Restored state: p0={self.core.p0} base={self.core.budget_base_remain} "
                f"quote={self.core.budget_quote_remain} lots={len(self.core.lot_stack)} "
                f"completed={self.core.completed}"
            )

        # Recover lot_id metadata from any reconciled open orders
        for order in self.cache.orders_open(instrument_id=self.instrument_id):
            cid = order.client_order_id.value
            lot_id = _lot_id_from_tags(getattr(order, "tags", None))
            if lot_id is not None:
                self._order_lot_id[cid] = lot_id

        self._bar_1m_type = BarType(
            self.instrument_id,
            BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
            AggregationSource.EXTERNAL,
        )
        self.subscribe_bars(self._bar_1m_type)

        if not self._is_backtest:
            self.subscribe_quote_ticks(self.instrument_id)
            # Request today's UTC 1m bars to restore day_open / day_high after restart
            now_utc = _ns_to_dt(self.clock.timestamp_ns())
            day_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
            try:
                self.request_bars(self._bar_1m_type, start=day_start, end=now_utc)
            except Exception as exc:
                self.log.warning(f"Historical day bar request skipped: {exc}")

            self.clock.set_timer(
                name=f"{self.grid_cfg.strategy_id}-heartbeat",
                interval=timedelta(seconds=self._heartbeat_secs),
                callback=self._on_heartbeat,
            )

        self.publisher.append_action(
            "bot_started",
            {
                "strategy_id": self.grid_cfg.strategy_id,
                "instrument_id": self.grid_cfg.instrument_id,
                "env": self._env_name,
                "dry_run": self._dry_run,
                "is_backtest": self._is_backtest,
                "p0": str(self.core.p0) if self.core.p0 is not None else None,
            },
        )
        self._publish_snapshot(status="RUNNING")

    def on_stop(self) -> None:
        self._stopping = True
        if self.grid_cfg.cancel_all_on_stop and not self._dry_run:
            try:
                self.cancel_all_orders(self.instrument_id)
            except Exception as exc:
                self.log.warning(f"cancel_all_orders on stop failed: {exc}")
        status = "COMPLETED" if self.core.completed else "STOPPED"
        self._persist_state()
        self._publish_snapshot(status=status)
        self.publisher.append_action(
            "bot_stopped",
            {
                "status": status,
                "base_remain": str(self.core.budget_base_remain),
                "quote_remain": str(self.core.budget_quote_remain),
                "realized_grid_pnl": str(self.core.realized_grid_pnl),
            },
        )
        self.store.close()

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, NTBar):
            ts = _ns_to_dt(data.ts_event)
            self.core.touch_day(
                ts,
                Decimal(str(data.open)),
                Decimal(str(data.high)),
            )

    def _on_heartbeat(self, _event: Any) -> None:
        if self._stopping:
            return
        self._publish_snapshot(status="COMPLETED" if self.core.completed else "RUNNING")
        if self._last_bid is not None and self._last_ask is not None:
            self._reconcile_orders(self.clock.timestamp_ns())

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------
    def on_quote_tick(self, tick: QuoteTick) -> None:
        if self._stopping or tick.instrument_id != self.instrument_id:
            return
        bid = Decimal(str(tick.bid_price))
        ask = Decimal(str(tick.ask_price))
        mid = (bid + ask) / Decimal("2")
        self._last_bid = bid
        self._last_ask = ask
        self._last_px = mid
        self.core.ensure_p0(mid)
        ts = _ns_to_dt(tick.ts_event)
        self.core.touch_day(ts, mid, mid)
        self._reconcile_orders(tick.ts_event)

    def on_bar(self, bar: NTBar) -> None:
        if self._stopping or bar.bar_type != self._bar_1m_type:
            return
        ts = _ns_to_dt(bar.ts_event)
        open_px = Decimal(str(bar.open))
        high_px = Decimal(str(bar.high))
        close_px = Decimal(str(bar.close))

        if self.core.p0 is None:
            self.core.ensure_p0(open_px)
        self.core.touch_day(ts, open_px, high_px)

        if self._is_backtest or self._last_bid is None or self._last_ask is None:
            self._last_bid = close_px
            self._last_ask = close_px
            self._last_px = close_px
            self._reconcile_orders(bar.ts_event)

    # ------------------------------------------------------------------
    # Order reconciliation (two-phase cancel-replace)
    # ------------------------------------------------------------------
    def _active_order_views(self) -> list[ActiveOrderView]:
        views: list[ActiveOrderView] = []
        for o in self.cache.orders_open(instrument_id=self.instrument_id):
            side_str: OrderSideStr = "BUY" if o.side == OrderSide.BUY else "SELL"
            cid = o.client_order_id.value
            views.append(
                ActiveOrderView(
                    client_order_id=cid,
                    side=side_str,
                    price=Decimal(str(o.price)),
                    qty=Decimal(str(o.quantity)),
                    leaves_qty=Decimal(str(o.leaves_qty)),
                    lot_id=self._order_lot_id.get(cid),
                )
            )
        return views

    def _effective_exchange_avail(
        self,
        active: list[ActiveOrderView],
    ) -> tuple[Decimal | None, Decimal | None]:
        acct = self.portfolio.account(self.instrument_id.venue)
        if acct is None or self._instrument is None:
            return (None, None)
        try:
            free_base_m = acct.balance_free(self._instrument.base_currency)
            free_quote_m = acct.balance_free(self._instrument.quote_currency)
            free_base = Decimal(str(free_base_m.as_double())) if free_base_m is not None else ZERO
            free_quote = Decimal(str(free_quote_m.as_double())) if free_quote_m is not None else ZERO
        except Exception:
            return (None, None)
        resting_sell_qty = sum((a.leaves_qty for a in active if a.side == "SELL"), ZERO)
        resting_buy_notional = sum(
            (a.leaves_qty * a.price * (Decimal("1") + self.grid_cfg.maker_fee) for a in active if a.side == "BUY"),
            ZERO,
        )
        return (free_base + resting_sell_qty, free_quote + resting_buy_notional)

    def _reconcile_orders(self, now_ns: int) -> None:
        if self._dry_run or self._stopping:
            return
        if self._last_bid is None or self._last_ask is None:
            return

        ctrl = self.publisher.read_control_strict()
        if ctrl is None:
            # Fail-closed when control.json is unreadable/corrupted
            paused_sell = True
            paused_buy = True
            cancel_all = False
        else:
            cancel_all = bool(ctrl.get("cancel_all", False))
            pause_all = bool(ctrl.get("pause_all", False))
            paused_sell = pause_all or bool(ctrl.get("pause_sell", False))
            paused_buy = pause_all or bool(ctrl.get("pause_buy", False))

        active = self._active_order_views()
        # Prune closed IDs from pending_cancel
        active_ids = {a.client_order_id for a in active}
        self._pending_cancel.intersection_update(active_ids)

        if cancel_all or self.core.completed:
            desired = []
        else:
            avail_base, avail_quote = self._effective_exchange_avail(active)
            desired = self.core.compute_desired_orders(
                self._last_bid,
                self._last_ask,
                exchange_avail_base=avail_base,
                exchange_avail_quote=avail_quote,
                paused_sell=paused_sell,
                paused_buy=paused_buy,
            )

        plan = self.order_sync.plan(
            desired=desired,
            active=active,
            pending_cancel=self._pending_cancel,
            pending_submit=self._pending_submit,
            now_ns=now_ns,
        )

        for cid_str in plan.to_cancel:
            cid = ClientOrderId(cid_str)
            order = self.cache.order(cid)
            if order is not None and not order.is_closed:
                self._pending_cancel.add(cid_str)
                self.cancel_order(order)

        for d in plan.to_submit:
            nt_side = OrderSide.BUY if d.side == "BUY" else OrderSide.SELL
            px = Price.from_str(f"{d.price:.{self.grid_cfg.price_precision}f}")
            qty = Quantity.from_str(f"{d.qty:.{self.grid_cfg.size_precision}f}")
            tags = [d.tag] if d.tag else None
            order = self.order_factory.limit(
                instrument_id=self.instrument_id,
                order_side=nt_side,
                quantity=qty,
                price=px,
                time_in_force=TimeInForce.GTC,
                post_only=True,
                tags=tags,
            )
            cid_str = order.client_order_id.value
            self._pending_submit[cid_str] = d.side
            if d.lot_id is not None:
                self._order_lot_id[cid_str] = d.lot_id
            self.submit_order(order)
            self.publisher.append_action(
                "order_submit",
                {
                    "client_order_id": cid_str,
                    "side": d.side,
                    "price": str(d.price),
                    "qty": str(d.qty),
                    "tag": d.tag,
                },
                ts=_ns_to_dt(now_ns).isoformat(),
            )

    # ------------------------------------------------------------------
    # Order events
    # ------------------------------------------------------------------
    def on_order_accepted(self, event: OrderAccepted) -> None:
        cid = event.client_order_id.value
        side = self._pending_submit.pop(cid, None)
        if side is not None:
            self.order_sync.record_order_ok(side)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        cid = event.client_order_id.value
        self._pending_cancel.discard(cid)
        self._pending_submit.pop(cid, None)
        if not self._stopping:
            self._reconcile_orders(event.ts_event)

    def on_order_expired(self, event: OrderExpired) -> None:
        cid = event.client_order_id.value
        self._pending_cancel.discard(cid)
        self._pending_submit.pop(cid, None)
        if not self._stopping:
            self._reconcile_orders(event.ts_event)

    def on_order_rejected(self, event: OrderRejected) -> None:
        cid = event.client_order_id.value
        side = self._pending_submit.pop(cid, None)
        self._pending_cancel.discard(cid)
        reason = getattr(event, "reason", "") or ""
        due_po = bool(getattr(event, "due_post_only", False))
        if side is not None and (due_po or _is_post_only_reject(reason)):
            self.order_sync.record_post_only_reject(side, event.ts_event)
        self.publisher.append_action(
            "order_rejected",
            {"client_order_id": cid, "side": side, "due_post_only": due_po, "reason": reason},
            ts=_ns_to_dt(event.ts_event).isoformat(),
        )

    def on_order_denied(self, event: OrderDenied) -> None:
        cid = event.client_order_id.value
        self._pending_submit.pop(cid, None)
        self._pending_cancel.discard(cid)
        self.publisher.append_action(
            "order_denied",
            {"client_order_id": cid, "reason": getattr(event, "reason", "")},
            ts=_ns_to_dt(event.ts_event).isoformat(),
        )

    def on_order_filled(self, event: OrderFilled) -> None:
        cid = event.client_order_id.value
        order = self.cache.order(event.client_order_id)
        side_str: OrderSideStr = "BUY" if event.order_side == OrderSide.BUY else "SELL"
        self.order_sync.record_order_ok(side_str)
        if order is None or order.is_closed:
            self._pending_submit.pop(cid, None)
            self._pending_cancel.discard(cid)

        fill_id = str(event.trade_id)
        px = Decimal(str(event.last_px))
        qty = Decimal(str(event.last_qty))
        fee = Decimal(str(event.commission.as_double())) if event.commission is not None else ZERO
        fee_asset = event.commission.currency.code if event.commission is not None else None
        ts_iso = _ns_to_dt(event.ts_event).isoformat()
        lot_id = self._order_lot_id.get(cid)

        record = self.core.apply_fill(
            fill_id=fill_id,
            side=side_str,
            price=px,
            qty=qty,
            fee=fee,
            fee_asset=fee_asset,
            ts=ts_iso,
            lot_id=lot_id,
        )
        if record is not None:
            self.store.record_fill(
                fill_id=fill_id,
                ts=ts_iso,
                strategy_id=self.grid_cfg.strategy_id,
                symbol=self.grid_cfg.instrument_id,
                side=side_str,
                price=str(px),
                qty=str(qty),
                fee=str(fee),
                lot_id=record["lot_id"],
                meta=record,
            )
            self._persist_state(ts=ts_iso)
            self.publisher.append_action(
                f"fill_{side_str.lower()}",
                record,
                ts=ts_iso,
            )
            if self.core.completed:
                self.publisher.append_action(
                    "grid_completed",
                    {"base_remain": str(self.core.budget_base_remain), "quote_remain": str(self.core.budget_quote_remain)},
                    ts=ts_iso,
                )
            self._publish_snapshot(status="COMPLETED" if self.core.completed else "RUNNING")

        if not self._stopping:
            self._reconcile_orders(event.ts_event)

    # ------------------------------------------------------------------
    # Persistence & snapshot
    # ------------------------------------------------------------------
    def _persist_state(self, ts: str | None = None) -> None:
        self.store.save_state(self._state_key, self.core.to_state_dict(), ts=ts)

    def _publish_snapshot(self, status: str) -> None:
        snap = self.core.snapshot(mark_price=self._last_px)
        snap["status"] = status
        snap["env"] = self._env_name
        snap["dry_run"] = self._dry_run
        snap["updated_at"] = utc_now_iso()
        self.publisher.write_snapshot(snap)
