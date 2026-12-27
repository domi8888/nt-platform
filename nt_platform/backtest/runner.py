"""Unified NautilusTrader BacktestEngine runner for spot strategies."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

from nt_platform.backtest.data import candles_to_bars, load_candles, make_spot_instrument
from nt_platform.registry import get_strategy, list_strategies
from nt_platform.runtime.state import StateReader


def run_spot_backtest(
    strategy_name: str,
    config_path: str | Path,
    data_path: str | Path,
    *,
    start: str | None = None,
    end: str | None = None,
    out_dir: str | Path | None = None,
    log_level: str = "ERROR",
) -> dict[str, Any]:
    from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.config import LoggingConfig
    from nautilus_trader.model.data import BarSpecification, BarType
    from nautilus_trader.model.enums import (
        AccountType,
        AggregationSource,
        BarAggregation,
        OmsType,
        PriceType,
    )
    from nautilus_trader.model.identifiers import Venue
    from nautilus_trader.model.objects import Money

    spec = get_strategy(strategy_name)
    cfg_path = Path(config_path)
    cfg = spec.config_cls.model_validate_json(cfg_path.read_text(encoding="utf-8"))

    candles = load_candles(data_path, start=start, end=end)
    if not candles:
        raise ValueError(f"No candles found in {data_path} for range {start}..{end}")

    inst, base_cur, quote_cur = make_spot_instrument(
        instrument_id_str=cfg.instrument_id,
        base_asset=cfg.base_asset,
        quote_asset=cfg.quote_asset,
        price_precision=cfg.price_precision,
        size_precision=cfg.size_precision,
        tick_size=cfg.tick_size,
        qty_step=cfg.qty_step,
        min_qty=Decimal("0.01"),
        min_notional=cfg.min_notional,
        maker_fee=cfg.maker_fee,
        taker_fee=cfg.taker_fee,
    )

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=f"NTP-BT-{cfg.strategy_id}".upper()[:32],
            logging=LoggingConfig(log_level=log_level, log_colors=False),
        )
    )
    venue = Venue("BINANCE")
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=None,
        starting_balances=[
            Money(cfg.budget_base, base_cur),
            Money(cfg.budget_quote, quote_cur),
        ],
        allow_cash_borrowing=False,
        bar_execution=True,
        bar_adaptive_high_low_ordering=False,
    )
    engine.add_instrument(inst)

    bar_1m_type = BarType(
        inst.id,
        BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )
    bars = candles_to_bars(candles, bar_1m_type, cfg.price_precision, cfg.size_precision)
    engine.add_data(bars)

    out_path = Path(out_dir) if out_dir is not None else None
    tmp_ctx = tempfile.TemporaryDirectory() if out_path is None else None
    data_dir = out_path if out_path is not None else Path(tmp_ctx.name)
    data_dir.mkdir(parents=True, exist_ok=True)

    strat = spec.strategy_cls(
        config=spec.strategy_config_cls(
            config_path=str(cfg_path.resolve()),
            data_dir=str(data_dir.resolve()),
            env_name="backtest",
            dry_run=False,
            is_backtest=True,
            heartbeat_secs=3600,
        )
    )
    engine.add_strategy(strat)
    engine.run()

    fills = list(strat.core.fills)
    p0 = strat.core.p0 if strat.core.p0 is not None else candles[0].open
    last_px = candles[-1].close
    end_base = strat.core.budget_base_remain
    end_quote = strat.core.budget_quote_remain
    start_equity = cfg.budget_base * candles[0].open + cfg.budget_quote
    end_equity = end_base * last_px + end_quote
    hold_equity = cfg.budget_base * last_px + cfg.budget_quote
    vs_hold = end_equity - hold_equity

    # Approximate equity drawdown across fills and bar endpoints
    peak = float(start_equity)
    max_dd = 0.0
    eq_b = cfg.budget_base
    eq_q = cfg.budget_quote
    fill_idx = 0
    for c in candles:
        while fill_idx < len(fills) and fills[fill_idx]["ts"] <= c.ts.isoformat():
            f = fills[fill_idx]
            qty = Decimal(f["qty"])
            px = Decimal(f["price"])
            fee = Decimal(f["fee"])
            if f["side"] == "SELL":
                eq_b -= qty
                eq_q += qty * px - fee
            else:
                eq_b += qty
                eq_q -= qty * px + fee
            fill_idx += 1
        mark = float(eq_b * c.close + eq_q)
        if mark > peak:
            peak = mark
        if peak > 0:
            dd = mark / peak - 1.0
            if dd < max_dd:
                max_dd = dd

    summary: dict[str, Any] = {
        "strategy": strategy_name,
        "strategy_id": cfg.strategy_id,
        "instrument_id": cfg.instrument_id,
        "start": candles[0].ts.isoformat(),
        "end": candles[-1].ts.isoformat(),
        "bars": len(candles),
        "p0": str(p0),
        "last": str(last_px),
        "start_equity": str(round(start_equity, 6)),
        "end_equity": str(round(end_equity, 6)),
        "hold_equity": str(round(hold_equity, 6)),
        "vs_hold": str(round(vs_hold, 6)),
        "end_base": str(end_base),
        "end_quote": str(round(end_quote, 6)),
        "sells": strat.core.sell_fills,
        "buys": strat.core.buy_fills,
        "total_sold_qty": str(strat.core.total_sold_qty),
        "total_bought_qty": str(strat.core.total_bought_qty),
        "realized_grid_pnl": str(round(strat.core.realized_grid_pnl, 6)),
        "open_lots": len(strat.core.lot_stack),
        "max_drawdown": round(max_dd, 6),
        "completed": strat.core.completed,
        "actions_count": len(StateReader(data_dir).read_actions(limit=10000)),
    }

    if out_path is not None:
        (out_path / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if fills:
            cols = list(fills[0].keys())
            with (out_path / "fills.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=cols)
                writer.writeheader()
                writer.writerows(fills)

    engine.dispose()
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run NautilusTrader backtest for an nt-platform spot strategy")
    p.add_argument("--strategy", required=True, help=f"Strategy name ({', '.join(list_strategies())})")
    p.add_argument("--config", required=True, help="Path to strategy JSON config")
    p.add_argument("--data", required=True, help="Path to 1m .feather or .csv candle file")
    p.add_argument("--start", default=None, help="Start ISO date/timestamp (UTC inclusive)")
    p.add_argument("--end", default=None, help="End ISO date/timestamp (UTC exclusive)")
    p.add_argument("--out", default=None, help="Optional output directory for metrics.json & fills.csv")
    p.add_argument("--log-level", default="ERROR", help="Nautilus log level (default ERROR)")
    args = p.parse_args(argv)

    summary = run_spot_backtest(
        args.strategy,
        args.config,
        args.data,
        start=args.start,
        end=args.end,
        out_dir=args.out,
        log_level=args.log_level,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
