"""Unit tests for OrderSyncEngine."""

from __future__ import annotations

from decimal import Decimal

from nt_platform.runtime.order_sync import ActiveOrderView, DesiredOrder, OrderSyncEngine


def test_keeps_exact_matches_and_submits_nothing():
    sync = OrderSyncEngine()
    desired = [
        DesiredOrder("SELL", Decimal("88.10"), Decimal("0.10")),
        DesiredOrder("SELL", Decimal("88.20"), Decimal("0.10")),
    ]
    active = [
        ActiveOrderView("O1", "SELL", Decimal("88.10"), Decimal("0.10"), Decimal("0.10")),
        ActiveOrderView("O2", "SELL", Decimal("88.20"), Decimal("0.10"), Decimal("0.10")),
    ]
    plan = sync.plan(desired, active, set(), {}, now_ns=1_000)
    assert plan.kept == ["O1", "O2"]
    assert plan.to_cancel == []
    assert plan.to_submit == []


def test_two_phase_cancel_before_submit_per_side():
    sync = OrderSyncEngine()
    desired = [
        DesiredOrder("SELL", Decimal("88.20"), Decimal("0.10")),
        DesiredOrder("BUY", Decimal("88.00"), Decimal("0.10")),
    ]
    active = [
        ActiveOrderView("S1", "SELL", Decimal("88.10"), Decimal("0.10"), Decimal("0.10")),
    ]
    # Phase 1: SELL must cancel S1 first (do NOT submit new SELL yet); BUY has no cancel so submits immediately.
    plan1 = sync.plan(desired, active, set(), {}, now_ns=1_000)
    assert plan1.to_cancel == ["S1"]
    assert [o.side for o in plan1.to_submit] == ["BUY"]

    # Still pending cancel -> do not submit SELL yet
    plan2 = sync.plan(desired, active, {"S1"}, {}, now_ns=2_000)
    assert plan2.to_cancel == []
    assert [o.side for o in plan2.to_submit] == ["BUY"]

    # After cancel confirmed -> SELL can now submit
    plan3 = sync.plan(desired, [], set(), {}, now_ns=3_000)
    assert plan3.to_cancel == []
    assert [(o.side, o.price) for o in plan3.to_submit] == [
        ("SELL", Decimal("88.20")),
        ("BUY", Decimal("88.00")),
    ]


def test_pending_submit_blocks_same_side_only():
    sync = OrderSyncEngine()
    desired = [
        DesiredOrder("SELL", Decimal("88.10"), Decimal("0.10")),
        DesiredOrder("BUY", Decimal("88.00"), Decimal("0.10")),
    ]
    plan = sync.plan(desired, [], set(), {"P1": "SELL"}, now_ns=1_000)
    assert [o.side for o in plan.to_submit] == ["BUY"]


def test_post_only_reject_exponential_backoff_and_reset():
    sync = OrderSyncEngine(initial_backoff_ms=500, max_backoff_ms=2000)
    desired = [DesiredOrder("SELL", Decimal("88.10"), Decimal("0.10"))]
    t0 = 10_000_000_000

    d1 = sync.record_post_only_reject("SELL", t0)
    assert d1 == 500_000_000
    assert sync.plan(desired, [], set(), {}, now_ns=t0 + 400_000_000).to_submit == []
    assert len(sync.plan(desired, [], set(), {}, now_ns=t0 + 500_000_000).to_submit) == 1

    d2 = sync.record_post_only_reject("SELL", t0)
    assert d2 == 1_000_000_000
    d3 = sync.record_post_only_reject("SELL", t0)
    assert d3 == 2_000_000_000
    d4 = sync.record_post_only_reject("SELL", t0)
    assert d4 == 2_000_000_000  # capped

    sync.record_order_ok("SELL")
    assert sync.reject_streak["SELL"] == 0
    assert len(sync.plan(desired, [], set(), {}, now_ns=t0).to_submit) == 1


def test_keeps_partially_filled_order_at_matching_price():
    sync = OrderSyncEngine()
    desired = [DesiredOrder("SELL", Decimal("88.10"), Decimal("0.05"))]
    active = [
        ActiveOrderView("P1", "SELL", Decimal("88.10"), Decimal("0.10"), Decimal("0.06")),
    ]
    plan = sync.plan(desired, active, set(), {}, now_ns=1_000)
    assert plan.kept == ["P1"]
    assert plan.to_cancel == []
    assert plan.to_submit == []
