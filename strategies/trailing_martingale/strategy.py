"""NautilusTrader adapter for the long-only trailing martingale.

Decision math lives in `core.py`. Order diffing and post-only backoff live in
`nt_platform.runtime.order_sync`.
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
from strategies.trailing_martingale.config import TrailingMartingaleConfig
from strategies.trailing_martingale.core import OrderIntent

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


class TrailingMartingaleNautilusConfig(StrategyConfig, frozen=True):
    config_path: str
    data_dir: str
    env_name: str = "testnet"
    heartbeat_secs: int = 5
    dry_run: bool = False
    is_backtest: bool = False


class TrailingMartingaleStrategy(Strategy):
    """Runs `TrailingMartingaleCore` on one Binance USDT-M perpetual."""

    def __init__(self, config: TrailingMartingaleNautilusConfig) -> None:
        super().__init__(config)
        self._cfg_path = Path(config.config_path)
        self.cfg = TrailingMartingaleConfig.model_validate_json(self._cfg_path.read_text(encoding="utf-8"))
        reasons = self.cfg.unsupported_reasons()
        if reasons:
            raise RuntimeError("trailing_martingale cannot run this config: " + "; ".join(reasons))
        self._env_name = config.env_name
        self._dry_run = config.dry_run
        self._is_backtest = config.is_backtest
        self._heartbeat_secs = max(1, int(config.heartbeat_secs))
        self.instrument_id = InstrumentId.from_str(self.cfg.instrument_id)
        from strategies.trailing_martingale.core import TrailingMartingaleCore

        self.core = TrailingMartingaleCore(self.cfg.to_params())
        self.order_sync = OrderSyncEngine(
            initial_backoff_ms=self.cfg.post_only_reject_backoff_ms,
            max_backoff_ms=self.cfg.max_reject_backoff_ms,
        )
        self.publisher = StatePublisher(config.data_dir)
        self.store = SQLiteStore(self.publisher.db_path)
        self._instrument = None
        self._bar_type: BarType | None = None
        self._last_bid: float | None = None
        self._last_ask: float | None = None
        self._pending_cancel: set[str] = set()
        self._pending_submit: dict[str, OrderSideStr] = {}
        self._stopping = False
        self._state_key = f"core:{self.cfg.strategy_id}"
        self.fill_count = 0

    def on_start(self) -> None:
        self._instrument = self.cache.instrument(self.instrument_id)
        if self._instrument is None:
            raise RuntimeError(f"Instrument {self.instrument_id} not found in cache")
        saved = self.store.load_state(self._state_key)
        if isinstance(saved, dict):
            self.core.load_state_dict(saved)
            self.log.info(f"Restored trailing-martingale state, bars_through={self.core.last_bar_ms}")
        self._adopt_cache_position()
        self._bar_type = BarType(
            self.instrument_id,
            BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
            AggregationSource.EXTERNAL,
        )
        self.subscribe_bars(self._bar_type)
        if not self._is_backtest:
            self.subscribe_quote_ticks(self.instrument_id)
            self._request_warmup()
            self.clock.set_timer(
                name=f"{self.cfg.strategy_id}-heartbeat",
                interval=timedelta(seconds=self._heartbeat_secs),
                callback=self._on_heartbeat,
            )
        self.publisher.append_action(
            "bot_started",
            {
                "strategy_id": self.cfg.strategy_id,
                "instrument_id": self.cfg.instrument_id,
                "env": self._env_name,
                "dry_run": self._dry_run,
                "is_backtest": self._is_backtest,
                "balance_source": "override" if self.cfg.live.balance_override else "account",
            },
        )
        self._publish_snapshot(status="RUNNING")

    def on_stop(self) -> None:
        self._stopping = True
        if self.cfg.cancel_all_on_stop and not self._dry_run:
            try:
                self.cancel_all_orders(self.instrument_id)
            except Exception as exc:
                self.log.warning(f"cancel_all_orders on stop failed: {exc}")
        self._persist_state()
        self._publish_snapshot(status="STOPPED")
        self.publisher.append_action("bot_stopped", {"fill_count": self.fill_count})
        self.store.close()

    def _request_warmup(self) -> None:
        span = self.cfg.bot.long.forager.unilateralness_ema_span_1m
        lookback = timedelta(minutes=int(span * 20) + 180)
        now = _ns_to_dt(self.clock.timestamp_ns())
        if self.core.last_bar_ms:
            start = datetime.fromtimestamp(self.core.last_bar_ms / 1000, tz=timezone.utc) + timedelta(minutes=1)
        else:
            start = now - lookback
        if start >= now or self._bar_type is None:
            return
        try:
            self.request_bars(self._bar_type, start=start, end=now)
        except Exception as exc:
            self.log.warning(f"Historical bar request skipped: {exc}")

    def _on_heartbeat(self, _event: Any) -> None:
        if self._stopping:
            return
        self._adopt_cache_position()
        self._publish_snapshot(status="RUNNING")
        if self._last_bid is not None and self._last_ask is not None:
            self._reconcile_orders(self.clock.timestamp_ns())

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, NTBar):
            self._ingest_bar(data)

    def on_quote_tick(self, tick: QuoteTick) -> None:
        if self._stopping or tick.instrument_id != self.instrument_id:
            return
        self._last_bid = float(tick.bid_price)
        self._last_ask = float(tick.ask_price)
        self._reconcile_orders(tick.ts_event)

    def on_bar(self, bar: NTBar) -> None:
        if self._stopping or bar.bar_type != self._bar_type:
            return
        self._ingest_bar(bar)
        if self._is_backtest or self._last_bid is None or self._last_ask is None:
            close_px = float(bar.close)
            self._last_bid = close_px
            self._last_ask = close_px
        age_ns = self.clock.timestamp_ns() - bar.ts_event
        if self._is_backtest or age_ns < 120_000_000_000:
            self._reconcile_orders(bar.ts_event)

    def _ingest_bar(self, bar: NTBar) -> None:
        self.core.ingest_bar(
            _ns_to_dt(bar.ts_event),
            float(bar.high),
            float(bar.low),
            float(bar.close),
        )

    def _adopt_cache_position(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.instrument_id)
        if not positions:
            self.core.note_exchange_position(0.0, 0.0)
            return
        pos = positions[0]
        signed = float(pos.signed_qty)
        avg = float(pos.avg_px_open) if pos.avg_px_open is not None else 0.0
        self.core.note_exchange_position(signed, avg)

    def _account_balance(self) -> float | None:
        if self._instrument is None:
            return None
        account = self.portfolio.account(self.instrument_id.venue)
        if account is None:
            return None
        try:
            money = account.balance_total(self._instrument.quote_currency)
        except Exception:
            return None
        if money is None:
            return None
        return float(money.as_double())

    def _active_orders(self) -> list[ActiveOrderView]:
        views: list[ActiveOrderView] = []
        for order in self.cache.orders_open(instrument_id=self.instrument_id):
            raw_price = getattr(order, "price", None)
            if raw_price is None:
                continue
            side: OrderSideStr = "BUY" if order.side == OrderSide.BUY else "SELL"
            cid = order.client_order_id.value
            views.append(
                ActiveOrderView(
                    client_order_id=cid,
                    side=side,
                    price=Decimal(str(raw_price)),
                    qty=Decimal(str(order.quantity)),
                    leaves_qty=Decimal(str(order.leaves_qty)),
                )
            )
        return views

    def _reconcile_orders(self, now_ns: int) -> None:
        if self._dry_run or self._stopping or self._last_bid is None or self._last_ask is None:
            return
        ctrl = self.publisher.read_control_strict()
        if ctrl is None:
            paused_buy = True
            paused_sell = True
            cancel_all = False
        else:
            cancel_all = bool(ctrl.get("cancel_all", False))
            pause_all = bool(ctrl.get("pause_all", False))
            paused_sell = pause_all or bool(ctrl.get("pause_sell", False))
            paused_buy = pause_all or bool(ctrl.get("pause_buy", False))
        active = self._active_orders()
        self._pending_cancel.intersection_update({a.client_order_id for a in active})
        if cancel_all:
            desired: list[OrderIntent] = []
        else:
            self._adopt_cache_position()
            desired = self.core.compute_orders(
                self._last_bid,
                self._last_ask,
                now_ns // 1_000_000,
                account_balance=self._account_balance(),
            )
            if paused_buy:
                desired = [d for d in desired if d.side != "BUY"]
            if paused_sell:
                desired = [d for d in desired if d.side != "SELL"]
        from nt_platform.runtime.order_sync import DesiredOrder

        plan = self.order_sync.plan(
            desired=[
                DesiredOrder(
                    side=d.side,  # type: ignore[arg-type]
                    price=Decimal(str(round(d.price, self.cfg.price_precision))),
                    qty=Decimal(str(round(d.qty, self.cfg.size_precision))),
                    tag="MKT" if d.market else d.tag,
                )
                for d in desired
            ],
            active=active,
            pending_cancel=self._pending_cancel,
            pending_submit=self._pending_submit,
            now_ns=now_ns,
        )
        by_key = {
            (d.side, round(d.price, self.cfg.price_precision), round(d.qty, self.cfg.size_precision)): d
            for d in desired
        }
        for cid_str in plan.to_cancel:
            order = self.cache.order(ClientOrderId(cid_str))
            if order is not None and not order.is_closed:
                self._pending_cancel.add(cid_str)
                self.cancel_order(order)
        for item in plan.to_submit:
            intent = by_key.get((item.side, float(item.price), float(item.qty)))
            self._submit(item.side, item.price, item.qty, intent.market if intent else False, intent.reduce_only if intent else item.side == "SELL", now_ns)

    def _submit(self, side: str, price: Decimal, qty: Decimal, market: bool, reduce_only: bool, now_ns: int) -> None:
        if self._instrument is None or qty <= 0:
            return
        nt_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL
        quantity = Quantity.from_str(f"{qty:.{self.cfg.size_precision}f}")
        if market:
            order = self.order_factory.market(
                instrument_id=self.instrument_id,
                order_side=nt_side,
                quantity=quantity,
                time_in_force=TimeInForce.IOC,
                reduce_only=reduce_only,
            )
        else:
            px = Price.from_str(f"{price:.{self.cfg.price_precision}f}")
            order = self.order_factory.limit(
                instrument_id=self.instrument_id,
                order_side=nt_side,
                quantity=quantity,
                price=px,
                time_in_force=TimeInForce.GTC,
                post_only=True,
                reduce_only=reduce_only,
            )
        cid = order.client_order_id.value
        self._pending_submit[cid] = side  # type: ignore[assignment]
        self.submit_order(order)
        self.publisher.append_action(
            "order_submit",
            {
                "client_order_id": cid,
                "side": side,
                "price": str(price),
                "qty": str(qty),
                "market": market,
                "reduce_only": reduce_only,
            },
            ts=_ns_to_dt(now_ns).isoformat(),
        )

    def on_order_accepted(self, event: OrderAccepted) -> None:
        side = self._pending_submit.pop(event.client_order_id.value, None)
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
        side: OrderSideStr = "BUY" if event.order_side == OrderSide.BUY else "SELL"
        self.order_sync.record_order_ok(side)
        order = self.cache.order(event.client_order_id)
        if order is None or order.is_closed:
            self._pending_submit.pop(cid, None)
            self._pending_cancel.discard(cid)
        signed = float(event.last_qty) if side == "BUY" else -float(event.last_qty)
        self.core.apply_fill(signed, float(event.last_px), event.ts_event // 1_000_000)
        self.fill_count += 1
        ts_iso = _ns_to_dt(event.ts_event).isoformat()
        fee = Decimal(str(event.commission.as_double())) if event.commission is not None else Decimal("0")
        self.store.record_fill(
            fill_id=str(event.trade_id),
            ts=ts_iso,
            strategy_id=self.cfg.strategy_id,
            symbol=self.cfg.instrument_id,
            side=side,
            price=str(event.last_px),
            qty=str(event.last_qty),
            fee=str(fee),
            lot_id=None,
            meta={"market": False},
        )
        self._persist_state(ts=ts_iso)
        self.publisher.append_action(
            f"fill_{side.lower()}",
            {"price": str(event.last_px), "qty": str(event.last_qty)},
            ts=ts_iso,
        )
        self._publish_snapshot(status="RUNNING")
        if not self._stopping:
            self._reconcile_orders(event.ts_event)

    def _persist_state(self, ts: str | None = None) -> None:
        self.store.save_state(self._state_key, self.core.to_state_dict(), ts=ts)

    def _publish_snapshot(self, status: str) -> None:
        snap = self.core.snapshot()
        snap["status"] = status
        snap["strategy_id"] = self.cfg.strategy_id
        snap["instrument_id"] = self.cfg.instrument_id
        snap["env"] = self._env_name
        snap["dry_run"] = self._dry_run
        snap["fill_count"] = self.fill_count
        snap["updated_at"] = utc_now_iso()
        self.publisher.write_snapshot(snap)
