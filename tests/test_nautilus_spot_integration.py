"""Integration tests for SpotInventoryGridStrategy & build_live_node on nautilus_trader v1.231.0."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

nautilus_trader = pytest.importorskip("nautilus_trader")

from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig  # noqa: E402
from nautilus_trader.config import LoggingConfig  # noqa: E402
from nautilus_trader.model.data import Bar, BarSpecification, BarType  # noqa: E402
from nautilus_trader.model.enums import (  # noqa: E402
    AccountType,
    AggregationSource,
    BarAggregation,
    OmsType,
    PriceType,
)
from nautilus_trader.model.identifiers import Venue  # noqa: E402
from nautilus_trader.model.objects import Money, Price, Quantity  # noqa: E402

from nt_platform.backtest.data import make_spot_instrument  # noqa: E402
from nt_platform.runtime.node import build_live_node  # noqa: E402
from nt_platform.runtime.state import StateReader  # noqa: E402
from nt_platform.runtime.store import SQLiteStore  # noqa: E402
from strategies.spot_inventory_grid.strategy import (  # noqa: E402
    SpotInventoryGridNautilusConfig,
    SpotInventoryGridStrategy,
)


def _write_cfg(path: Path, **overrides) -> Path:
    cfg = {
        "strategy": "spot_inventory_grid",
        "strategy_id": "test-pddb-spot",
        "instrument_id": "PDDBUSDT.BINANCE",
        "base_asset": "PDDB",
        "quote_asset": "USDT",
        "budget_base": "10",
        "budget_quote": "0",
        "p0": "88.00",
        "sell_out_span": "10",
        "step": "0.10",
        "rip_day_up": "4.0",
        "rip_step": "0.20",
        "max_sell_levels": 5,
        "max_buy_levels": 3,
        "min_qty": "0.06",
        "min_notional": "5.0",
        "maker_fee": "0",
    }
    cfg.update(overrides)
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def test_nautilus_cash_account_sell_and_buyback_smoke(tmp_path: Path):
    cfg_path = _write_cfg(tmp_path / "cfg.json")
    inst, base_cur, quote_cur = make_spot_instrument(
        instrument_id_str="PDDBUSDT.BINANCE",
        base_asset="PDDB",
        quote_asset="USDT",
        maker_fee=Decimal("0"),
    )

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="SPOT-BT-SMOKE",
            logging=LoggingConfig(log_level="ERROR", log_colors=False),
        )
    )
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[Money(10, base_cur), Money(0, quote_cur)],
        allow_cash_borrowing=False,
        bar_execution=True,
        bar_adaptive_high_low_ordering=False,
    )
    engine.add_instrument(inst)

    bar_type = BarType(
        inst.id,
        BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )

    # Test-only oscillation: climb 88.00 -> 88.60 to fill multiple sell levels, then pull back to 87.90
    t0 = datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc)
    prices = [
        88.00,
        88.12,
        88.22,
        88.32,
        88.42,
        88.55,
        88.40,
        88.25,
        88.10,
        88.00,
        87.90,
        87.95,
    ]
    bars = []
    for i, px in enumerate(prices):
        ts_ns = int((t0 + timedelta(minutes=i + 1)).timestamp() * 1_000_000_000)
        bars.append(
            Bar(
                bar_type,
                Price.from_str(f"{px:.2f}"),
                Price.from_str(f"{px + 0.05:.2f}"),
                Price.from_str(f"{px - 0.05:.2f}"),
                Price.from_str(f"{px:.2f}"),
                Quantity.from_str("5.00"),
                ts_ns,
                ts_ns,
            )
        )
    engine.add_data(bars)

    data_dir = tmp_path / "rt"
    strat = SpotInventoryGridStrategy(
        config=SpotInventoryGridNautilusConfig(
            config_path=str(cfg_path),
            data_dir=str(data_dir),
            env_name="backtest",
            is_backtest=True,
        )
    )
    engine.add_strategy(strat)
    engine.run()

    assert strat.core.sell_fills >= 1
    assert strat.core.budget_base_remain >= Decimal("0")
    assert strat.core.budget_quote_remain >= Decimal("0")
    # Ensure account never went negative
    acct = engine.portfolio.account(Venue("BINANCE"))
    assert acct is not None
    assert acct.balance_total(base_cur).as_double() >= 0.0
    assert acct.balance_total(quote_cur).as_double() >= 0.0

    reader = StateReader(data_dir)
    snap = reader.read_snapshot()
    assert snap is not None
    assert snap["status"] == "STOPPED"
    action_types = {a["type"] for a in reader.read_actions(limit=200)}
    assert "bot_started" in action_types
    assert "order_submit" in action_types
    assert "fill_sell" in action_types
    assert "bot_stopped" in action_types

    # Verify SQLite state persisted for restart recovery
    store = SQLiteStore(data_dir / "state.db")
    saved = store.load_state("core:test-pddb-spot")
    assert saved is not None
    assert saved["p0"] == "88.00"
    assert saved["sell_fills"] == strat.core.sell_fills
    store.close()
    engine.dispose()


def test_build_live_node_spot_testnet_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = _write_cfg(tmp_path / "live_cfg.json")
    monkeypatch.setenv("BINANCE_SPOT_TESTNET_API_KEY", "dummy-key")
    monkeypatch.setenv("BINANCE_SPOT_TESTNET_API_SECRET", "dummy-secret")

    node = build_live_node(
        "spot_inventory_grid",
        cfg_path,
        "testnet",
        tmp_path / "live_rt",
        dry_run=True,
    )
    try:
        assert node is not None
    finally:
        node.dispose()


def test_build_live_node_spot_demo_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = _write_cfg(tmp_path / "demo_cfg.json")
    monkeypatch.delenv("BINANCE_SPOT_DEMO_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_SPOT_DEMO_API_SECRET", raising=False)
    monkeypatch.delenv("BINANCE_DEMO_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_DEMO_API_SECRET", raising=False)
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", "dummy-key")
    monkeypatch.setenv("BINANCE_TESTNET_API_SECRET", "dummy-secret")

    node = build_live_node(
        "spot_inventory_grid",
        cfg_path,
        "demo",
        tmp_path / "demo_rt",
        dry_run=True,
    )
    try:
        assert node is not None
    finally:
        node.dispose()


def test_secret_file_env_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = _write_cfg(tmp_path / "live_file_cfg.json")
    pem_path = tmp_path / "dummy_ed25519.pem"
    pem_path.write_text("-----BEGIN PRIVATE KEY-----\ndummy\n-----END PRIVATE KEY-----\n", encoding="utf-8")
    monkeypatch.delenv("BINANCE_SPOT_API_SECRET", raising=False)
    monkeypatch.delenv("BINANCE_API_SECRET", raising=False)
    monkeypatch.setenv("BINANCE_SPOT_API_KEY", "dummy-live-key")
    monkeypatch.setenv("BINANCE_SPOT_API_SECRET_FILE", str(pem_path))

    node = build_live_node(
        "spot_inventory_grid",
        cfg_path,
        "live",
        tmp_path / "live_file_rt",
        dry_run=True,
    )
    try:
        assert node is not None
    finally:
        node.dispose()
