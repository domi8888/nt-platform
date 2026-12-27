"""Unit tests for SpotInventoryGridCore (pure Decimal math)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from strategies.spot_inventory_grid.config import SpotInventoryGridConfig
from strategies.spot_inventory_grid.core import (
    SpotInventoryGridCore,
    last_sell_price,
    next_sell_price,
    prev_buy_price,
)


def _ts(hour: int = 0, minute: int = 0, day: int = 19) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


def _cfg(**overrides) -> SpotInventoryGridConfig:
    base = dict(
        budget_base=Decimal("10"),
        budget_quote=Decimal("0"),
        p0=Decimal("88.00"),
        sell_out_span=Decimal("10"),
        step=Decimal("0.10"),
        rip_day_up=Decimal("4.0"),
        rip_step=Decimal("0.20"),
        max_sell_levels=5,
        max_buy_levels=3,
        min_qty=Decimal("0.06"),
        min_notional=Decimal("5.0"),
        maker_fee=Decimal("0"),
    )
    base.update(overrides)
    return SpotInventoryGridConfig(**base)


def test_grid_price_helpers_exact_decimal():
    t = Decimal("0.01")
    assert next_sell_price(Decimal("88.04"), Decimal("0.10"), t) == Decimal("88.10")
    assert next_sell_price(Decimal("88.10"), Decimal("0.10"), t) == Decimal("88.20")
    assert prev_buy_price(Decimal("88.04"), Decimal("0.10"), t) == Decimal("88.00")
    assert prev_buy_price(Decimal("88.00"), Decimal("0.10"), t) == Decimal("87.90")
    assert last_sell_price(Decimal("98.04"), Decimal("0.10"), t) == Decimal("98.00")
    assert last_sell_price(Decimal("98.04"), Decimal("0.20"), t) == Decimal("98.00")


def test_rip_regime_switches_and_resets_next_utc_day():
    core = SpotInventoryGridCore(_cfg())
    core.touch_day(_ts(0, 0, 19), Decimal("88.00"), Decimal("91.99"))
    assert core.regime() == (Decimal("98.00"), Decimal("0.10"))

    core.touch_day(_ts(0, 1, 19), Decimal("88.00"), Decimal("92.10"))
    assert core.regime() == (Decimal("102.10"), Decimal("0.20"))

    core.touch_day(_ts(0, 0, 20), Decimal("91.00"), Decimal("91.20"))
    assert core.regime() == (Decimal("98.00"), Decimal("0.10"))


def test_multi_level_sell_ladder_respects_depth_and_min_notional():
    core = SpotInventoryGridCore(_cfg())
    orders = core.compute_desired_orders(Decimal("88.03"), Decimal("88.05"))
    sells = [o for o in orders if o.side == "SELL"]
    assert len(sells) == 5
    assert [o.price for o in sells] == [
        Decimal("88.10"),
        Decimal("88.20"),
        Decimal("88.30"),
        Decimal("88.40"),
        Decimal("88.50"),
    ]
    assert all(o.qty >= Decimal("0.06") for o in sells)
    assert all(o.qty * o.price >= Decimal("5.0") for o in sells)
    assert sum(o.qty for o in sells) <= Decimal("10")


def test_lifo_lot_stack_multi_buyback_and_high_water_sell_gate():
    core = SpotInventoryGridCore(_cfg(max_sell_levels=3, max_buy_levels=3))
    # Simulate 3 consecutive sells climbing up
    for i, px in enumerate(["88.10", "88.20", "88.30"], start=1):
        core.apply_fill(
            fill_id=f"S{i}",
            side="SELL",
            price=Decimal(px),
            qty=Decimal("0.10"),
            fee=Decimal("0"),
            ts=_ts(0, i).isoformat(),
        )
    assert len(core.lot_stack) == 3

    # Price drops to 88.00: buy-backs should target LIFO top 3 below ask,
    # and sell ladder must stay strictly ABOVE 88.30 (high-water LIFO gate)!
    orders = core.compute_desired_orders(Decimal("88.00"), Decimal("88.02"))
    sells = [o for o in orders if o.side == "SELL"]
    buys = [o for o in orders if o.side == "BUY"]
    assert len(sells) == 3
    assert sells[0].price == Decimal("88.40")
    assert len(buys) == 3
    assert [b.price for b in buys] == [Decimal("88.00"), Decimal("87.90"), Decimal("87.80")]

    # When ask is above all sell_px - step, buys sit at each lot's sell_px - step
    orders2 = core.compute_desired_orders(Decimal("88.25"), Decimal("88.27"))
    buys2 = [o for o in orders2 if o.side == "BUY"]
    assert [b.price for b in buys2] == [Decimal("88.20"), Decimal("88.10"), Decimal("88.00")]


def test_partial_fill_and_idempotency():
    core = SpotInventoryGridCore(_cfg())
    r1 = core.apply_fill(
        fill_id="S1",
        side="SELL",
        price=Decimal("88.10"),
        qty=Decimal("0.20"),
        ts=_ts(0, 1).isoformat(),
    )
    assert r1 is not None
    # Duplicate fill_id is ignored
    assert (
        core.apply_fill(
            fill_id="S1",
            side="SELL",
            price=Decimal("88.10"),
            qty=Decimal("0.20"),
            ts=_ts(0, 1).isoformat(),
        )
        is None
    )
    lot_id = r1["lot_id"]
    # Partial buy-back of 0.08
    r2 = core.apply_fill(
        fill_id="B1",
        side="BUY",
        price=Decimal("88.00"),
        qty=Decimal("0.08"),
        ts=_ts(0, 2).isoformat(),
        lot_id=lot_id,
    )
    assert r2 is not None
    assert len(core.lot_stack) == 1
    assert core.lot_stack[0].remaining_qty == Decimal("0.12")
    assert core.realized_grid_pnl == Decimal("0.008")

    # Remainder 0.12 closes the lot
    core.apply_fill(
        fill_id="B2",
        side="BUY",
        price=Decimal("88.00"),
        qty=Decimal("0.12"),
        ts=_ts(0, 3).isoformat(),
        lot_id=lot_id,
    )
    assert len(core.lot_stack) == 0
    assert core.budget_base_remain == Decimal("10")
    assert core.realized_grid_pnl == Decimal("0.020")


def test_completed_on_sellout_returns_no_orders():
    core = SpotInventoryGridCore(_cfg(budget_base=Decimal("0.20"), min_qty=Decimal("0.06")))
    core.apply_fill(
        fill_id="S1",
        side="SELL",
        price=Decimal("98.00"),
        qty=Decimal("0.18"),
        ts=_ts(0, 1).isoformat(),
    )
    assert core.budget_base_remain == Decimal("0.02")
    assert core.completed is True
    assert core.compute_desired_orders(Decimal("95.00"), Decimal("95.02")) == []


def test_state_serialization_round_trip():
    core = SpotInventoryGridCore(_cfg())
    core.touch_day(_ts(0, 0), Decimal("88.00"), Decimal("92.50"))
    core.apply_fill(
        fill_id="S1",
        side="SELL",
        price=Decimal("88.20"),
        qty=Decimal("0.15"),
        ts=_ts(0, 1).isoformat(),
    )
    dumped = core.to_state_dict()
    restored = SpotInventoryGridCore(_cfg(p0=None))
    restored.load_state_dict(dumped, fill_ids={"S1"})
    assert restored.p0 == Decimal("88.00")
    assert restored.day_up() == Decimal("4.50")
    assert restored.budget_base_remain == Decimal("9.85")
    assert len(restored.lot_stack) == 1
    assert "S1" in restored.processed_fill_ids


def test_commission_currency_accounting():
    core = SpotInventoryGridCore(
        _cfg(base_asset="ETH", quote_asset="USDT", budget_base=Decimal("1.0"), min_qty=Decimal("0.005"))
    )
    # SELL with BNB fee: USDT and ETH must NOT be deducted; BNB tracked separately
    r1 = core.apply_fill(
        fill_id="S_BNB",
        side="SELL",
        price=Decimal("1600.00"),
        qty=Decimal("0.01"),
        fee=Decimal("0.0001"),
        fee_asset="BNB",
        ts=_ts(0, 1).isoformat(),
    )
    assert core.budget_base_remain == Decimal("0.99")
    assert core.budget_quote_remain == Decimal("16.00")
    assert core.fees_by_asset == {"BNB": Decimal("0.0001")}

    # BUY with BNB fee: realized_grid_pnl uses exact sell - buy without subtracting BNB
    core.apply_fill(
        fill_id="B_BNB",
        side="BUY",
        price=Decimal("1599.90"),
        qty=Decimal("0.01"),
        fee=Decimal("0.0002"),
        fee_asset="BNB",
        ts=_ts(0, 2).isoformat(),
        lot_id=r1["lot_id"],
    )
    assert core.budget_quote_remain == Decimal("0.0010")
    assert core.realized_grid_pnl == Decimal("0.0010")
    assert core.fees_by_asset == {"BNB": Decimal("0.0003")}

    # BUY with base-asset (ETH) fee: deducted from budget_base_remain
    r2 = core.apply_fill(
        fill_id="S_Q",
        side="SELL",
        price=Decimal("1600.00"),
        qty=Decimal("0.01"),
        fee=Decimal("0.005"),
        fee_asset="USDT",
        ts=_ts(0, 3).isoformat(),
    )
    assert core.budget_quote_remain == Decimal("15.9960")
    core.apply_fill(
        fill_id="B_ETH",
        side="BUY",
        price=Decimal("1599.00"),
        qty=Decimal("0.01"),
        fee=Decimal("0.00001"),
        fee_asset="ETH",
        ts=_ts(0, 4).isoformat(),
        lot_id=r2["lot_id"],
    )
    assert core.budget_base_remain == Decimal("0.99999")
    assert core.fees_by_asset["USDT"] == Decimal("0.005")
    assert core.fees_by_asset["ETH"] == Decimal("0.00001")


def test_min_sell_price_blocks_selling_below_floor():
    core = SpotInventoryGridCore(
        _cfg(
            p0=Decimal("90.00"),
            min_sell_price=Decimal("90.00"),
            sell_out_span=Decimal("10"),
            step=Decimal("0.10"),
            budget_base=Decimal("10"),
            max_sell_levels=5,
        )
    )
    # Well below floor -> starts strictly at 90.00
    orders_low = core.compute_desired_orders(Decimal("88.50"), Decimal("88.52"))
    assert [o.price for o in orders_low if o.side == "SELL"] == [
        Decimal("90.00"),
        Decimal("90.10"),
        Decimal("90.20"),
        Decimal("90.30"),
        Decimal("90.40"),
    ]
    # Just below floor (live PDDB 89.86) -> still starts at 90.00
    orders_near = core.compute_desired_orders(Decimal("89.86"), Decimal("89.90"))
    assert [o.price for o in orders_near if o.side == "SELL"] == [
        Decimal("90.00"),
        Decimal("90.10"),
        Decimal("90.20"),
        Decimal("90.30"),
        Decimal("90.40"),
    ]
    # Above floor -> normal next grid strictly above bid
    orders_above = core.compute_desired_orders(Decimal("90.05"), Decimal("90.08"))
    assert [o.price for o in orders_above if o.side == "SELL"] == [
        Decimal("90.10"),
        Decimal("90.20"),
        Decimal("90.30"),
        Decimal("90.40"),
        Decimal("90.50"),
    ]
