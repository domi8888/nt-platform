"""Unit tests for SQLiteStore and StatePublisher/StateReader."""

from __future__ import annotations

from pathlib import Path

from nt_platform.runtime.state import StatePublisher, StateReader
from nt_platform.runtime.store import SQLiteStore


def test_sqlite_store_kv_and_idempotent_fills(tmp_path: Path):
    store = SQLiteStore(tmp_path / "state.db")
    store.save_state("core:test", {"p0": "88.00", "lots": []})
    assert store.load_state("core:test") == {"p0": "88.00", "lots": []}

    inserted1 = store.record_fill(
        fill_id="T1",
        ts="2026-12-20T00:00:00+00:00",
        strategy_id="test",
        symbol="PDDBUSDT.BINANCE",
        side="SELL",
        price="88.10",
        qty="0.10",
        fee="0",
        lot_id="L000001",
    )
    inserted2 = store.record_fill(
        fill_id="T1",
        ts="2026-12-20T00:00:00+00:00",
        strategy_id="test",
        symbol="PDDBUSDT.BINANCE",
        side="SELL",
        price="88.10",
        qty="0.10",
        fee="0",
        lot_id="L000001",
    )
    assert inserted1 is True
    assert inserted2 is False
    assert store.load_fill_ids("test") == {"T1"}

    store.append_event(strategy_id="test", event_type="ping", payload={"ok": True})
    store.close()


def test_state_publisher_and_fail_closed_control(tmp_path: Path):
    pub = StatePublisher(tmp_path)
    reader = StateReader(tmp_path)

    pub.write_snapshot({"status": "RUNNING", "p0": "88.00"})
    assert reader.read_snapshot()["p0"] == "88.00"

    pub.append_action("order_submit", {"side": "SELL"})
    actions = reader.read_actions()
    assert len(actions) == 1
    assert actions[0]["type"] == "order_submit"

    # Absent control.json returns default unpaused flags
    ctrl = pub.read_control_strict()
    assert ctrl["pause_sell"] is False
    assert ctrl["pause_buy"] is False

    # Corrupt control.json returns None (fail-closed)
    pub.control_path.write_text("{bad json", encoding="utf-8")
    assert pub.read_control_strict() is None

    # Valid patch restores control
    reader.update_control(pause_sell=True)
    ctrl2 = pub.read_control_strict()
    assert ctrl2["pause_sell"] is True
    assert ctrl2["pause_buy"] is False
