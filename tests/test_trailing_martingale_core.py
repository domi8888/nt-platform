"""Core math for the long-only trailing martingale. Numbers here are synthetic."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from strategies.trailing_martingale.config import TrailingMartingaleConfig
from strategies.trailing_martingale.core import (
    CloseSpec,
    CooldownSpec,
    EntrySpec,
    ExchangeSpec,
    RiskSpec,
    SideSpec,
    TrailingBundle,
    TrailingMartingaleCore,
    TrailingMartingaleParams,
)
from strategies.trailing_martingale.replay import replay

LIVE_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "vps"
    / "hosts"
    / "bot-tokyo"
    / "configs"
    / "utabot2_virtual-vol_eater_v2.json"
)


def _params(**overrides) -> TrailingMartingaleParams:
    entry = dict(
        ema_span_0=4.0,
        ema_span_1=16.0,
        double_down_factor=0.5,
        ema_gate_mode="initial",
        initial_ema_dist=0.01,
        initial_qty_pct=0.1,
        threshold_base_pct=0.02,
        threshold_we_weight=0.0,
        threshold_volatility_1h_weight=0.0,
        threshold_volatility_1m_weight=0.0,
        retracement_base_pct=0.0,
        retracement_volatility_1h_weight=0.0,
        retracement_volatility_1m_weight=0.0,
        retracement_we_weight=0.0,
    )
    close = dict(
        qty_pct=0.3,
        threshold_base_pct=0.02,
        threshold_we_weight=-0.01,
        threshold_volatility_1h_weight=0.0,
        threshold_volatility_1m_weight=0.0,
        retracement_base_pct=0.0,
        retracement_volatility_1h_weight=0.0,
        retracement_volatility_1m_weight=0.0,
    )
    cooldown = dict(
        base_minutes=0.0,
        min_minutes=0.0,
        max_minutes=120.0,
        exposure_weight=0.0,
        adverse_weight=0.0,
        unilateralness_span=2.0,
    )
    risk = dict(
        n_positions=1,
        total_wallet_exposure_limit=1.0,
        entry_gate_enabled=True,
        entry_gate_threshold=1.0,
        we_excess_allowance_pct=0.0,
    )
    entry.update(overrides.pop("entry", {}))
    close.update(overrides.pop("close", {}))
    cooldown.update(overrides.pop("cooldown", {}))
    risk.update(overrides.pop("risk", {}))
    return TrailingMartingaleParams(
        side=SideSpec(
            entry=EntrySpec(**entry),
            close=CloseSpec(**close),
            risk=RiskSpec(**risk),
            cooldown=CooldownSpec(**cooldown),
            volatility_ema_span_1m=overrides.pop("vol_span_1m", 2.0),
            volatility_ema_span_1h=overrides.pop("vol_span_1h", 2.0),
        ),
        exchange=ExchangeSpec(price_step=0.1, qty_step=0.001, min_qty=0.001, min_cost=0.0),
        market_orders_allowed=True,
        market_order_near_touch_threshold=0.0,
        balance_override=1000.0,
    )


def _core(**overrides) -> TrailingMartingaleCore:
    return TrailingMartingaleCore(_params(**overrides))


def _bar(core: TrailingMartingaleCore, minute: int, price: float = 100.0, high: float | None = None, low: float | None = None) -> None:
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)
    core.ingest_bar(ts, high if high is not None else price, low if low is not None else price, price)


def test_trailing_bundle_matches_passivbot_sequence():
    bundle = TrailingBundle()
    for high, low, close in ((11.0, 9.0, 10.0), (12.0, 10.0, 11.0), (9.0, 7.5, 8.0), (15.0, 13.0, 14.0)):
        bundle.update(high, low, close)
    assert bundle.min_since_open == 7.5
    assert bundle.max_since_min == 15.0
    assert bundle.max_since_open == 15.0
    assert bundle.min_since_max == 14.0


def test_initial_entry_sits_under_the_ema_band():
    core = _core()
    _bar(core, 0, 100.0)
    orders = core.compute_orders(100.0, 100.0, now_ms=0)
    buys = [o for o in orders if o.side == "BUY"]
    assert len(buys) == 1
    assert buys[0].price == pytest.approx(99.0)
    assert buys[0].qty == pytest.approx(1.010)
    assert buys[0].market is False
    assert buys[0].tag == "entry_initial"


def test_reentry_uses_position_threshold_and_double_down():
    core = _core()
    _bar(core, 0, 100.0)
    core.position_size = 4.0
    core.position_price = 100.0
    orders = core.compute_orders(100.0, 100.0, now_ms=0)
    buy = next(o for o in orders if o.side == "BUY")
    sell = next(o for o in orders if o.side == "SELL")
    assert buy.price == pytest.approx(98.0)
    assert buy.qty == pytest.approx(2.0)
    assert sell.price == pytest.approx(101.6)
    assert sell.qty == pytest.approx(3.0)
    assert sell.reduce_only is True
    assert sell.market is False


def test_volatility_widens_the_entry_gap():
    core = _core(entry={"threshold_volatility_1m_weight": 10.0}, vol_span_1m=1.0)
    # log(101/99) ≈ 0.02; span 1 makes the EMA equal that bar.
    _bar(core, 0, 100.0, high=101.0, low=99.0)
    core.position_size = 4.0
    core.position_price = 100.0
    buy = next(o for o in core.compute_orders(100.0, 100.0, 0) if o.side == "BUY")
    # multiplier = 1 + vol*10 > 1, so the bid is below the 2% grid price of 98.
    assert buy.price < 98.0


def test_exposure_gate_blocks_another_entry_at_the_cap():
    core = _core()
    _bar(core, 0, 100.0)
    core.position_size = 10.0
    core.position_price = 100.0
    orders = core.compute_orders(100.0, 100.0, 0)
    assert not any(o.side == "BUY" for o in orders)
    assert core.entry_block == "exposure_gate"


def test_cooldown_blocks_until_the_delay_elapses():
    core = _core(cooldown={"base_minutes": 10.0, "adverse_weight": 0.0})
    _bar(core, 0, 100.0)
    core.apply_fill(1.0, 100.0, ts_ms=0)
    blocked = core.compute_orders(100.0, 100.0, now_ms=5 * 60_000)
    assert not any(o.side == "BUY" for o in blocked)
    assert core.entry_block == "cooldown"
    opened = core.compute_orders(100.0, 100.0, now_ms=10 * 60_000)
    assert any(o.side == "BUY" for o in opened)


def test_adverse_weight_holds_entries_until_the_rms_window_is_full():
    core = _core(cooldown={"adverse_weight": 20.0, "unilateralness_span": 2.0})
    for i in range(3):
        _bar(core, i, 100.0 + i)
    assert core.compute_orders(103.0, 103.0, now_ms=0) == [] or all(
        o.side != "BUY" for o in core.compute_orders(103.0, 103.0, now_ms=0)
    )
    assert core.entry_block == "unilateralness_warmup"


def test_state_roundtrip_drops_non_finite_trailing_values():
    core = _core()
    _bar(core, 0, 100.0)
    raw = json.loads(json.dumps(core.to_state_dict()))
    assert raw["trailing"]["min_since_open"] is None
    restored = _core()
    restored.load_state_dict(raw)
    assert restored.last_bar_ms == core.last_bar_ms
    assert math_bands(restored) == math_bands(core)


def math_bands(core: TrailingMartingaleCore):
    return core.ema_bands()


def test_replay_fills_a_resting_bid_when_the_bar_trades_through():
    core = _core()
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bars = []
    for i in range(3):
        px = 100.0
        bars.append((start + timedelta(minutes=i), px, px, px, px))
    bars.append((start + timedelta(minutes=3), 99.0, 100.0, 98.0, 99.0))
    fills = replay(core, bars)
    buys = [f for f in fills if f["side"] == "BUY"]
    assert buys
    assert buys[0]["price"] == pytest.approx(99.0)


def test_example_config_is_tradable_and_short_is_rejected():
    path = Path(__file__).resolve().parents[1] / "configs" / "trailing_martingale.example.json"
    cfg = TrailingMartingaleConfig.model_validate_json(path.read_text(encoding="utf-8"))
    assert cfg.unsupported_reasons() == []
    params = cfg.to_params()
    assert params.side.entry.ema_gate_mode == "initial"
    assert params.side.entry.retracement_base_pct == 0
    short = {
        "live": {"strategy_kind": "trailing_martingale", "balance_override": 1000},
        "bot": {"short": {"risk": {"n_positions": 1, "total_wallet_exposure_limit": 1}}},
    }
    rejected = TrailingMartingaleConfig.model_validate(short)
    assert any("short" in reason for reason in rejected.unsupported_reasons())


def test_deployment_config_is_a_long_grid_this_port_can_run():
    if not LIVE_CONFIG.exists():
        pytest.skip("deployment config is not on this machine")
    cfg = TrailingMartingaleConfig.model_validate_json(LIVE_CONFIG.read_text(encoding="utf-8"))
    assert cfg.unsupported_reasons() == []
    assert cfg.live.strategy_kind == "trailing_martingale"
    assert cfg.bot.long.risk.n_positions == 1
    assert cfg.bot.short.risk.n_positions == 0
    assert cfg.bot.long.strategy.trailing_martingale.entry.retracement_base_pct == 0
    assert cfg.bot.long.strategy.trailing_martingale.entry.ema_gate_mode == "initial"
    assert cfg.bot.long.unstuck.enabled is False
    assert cfg.bot.long.hsl.enabled is False
    core = TrailingMartingaleCore(cfg.to_params())
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(2):
        core.ingest_bar(start + timedelta(minutes=i), 100.0, 100.0, 100.0)
    core.compute_orders(100.0, 100.0, now_ms=120_000)
    assert core.entry_block == "unilateralness_warmup"
    # Flat prices make the directionality score zero once the 20-span window fills.
    for i in range(2, 1300):
        core.ingest_bar(start + timedelta(minutes=i), 100.0, 100.0, 100.0)
    orders = core.compute_orders(100.0, 100.0, now_ms=1300 * 60_000)
    assert any(order.side == "BUY" for order in orders)
    assert not any(order.side == "SELL" for order in orders)
