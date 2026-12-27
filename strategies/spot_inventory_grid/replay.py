"""Fast pure-Python 1m replay for spot_inventory_grid across the 020 benchmark windows."""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from nt_platform.backtest.data import Candle, load_candles
from nt_platform.runtime.order_sync import ActiveOrderView, OrderSideStr, OrderSyncEngine
from strategies.spot_inventory_grid.config import SpotInventoryGridConfig
from strategies.spot_inventory_grid.core import ZERO, SpotInventoryGridCore

BENCHMARK_WINDOWS: dict[str, tuple[str | None, str | None]] = {
    "last_3d": ("last_3d", None),
    "nov19": ("2026-11-19", "2026-11-20"),
    "nov19_22": ("2026-11-19", "2026-11-23"),
    "dec11_14": ("2026-12-11", "2026-12-15"),
    "oct01_dec18": ("2026-10-01", "2026-12-19"),
}


def replay_candles(
    candles: list[Candle],
    cfg: SpotInventoryGridConfig,
) -> dict[str, Any]:
    if not candles:
        raise ValueError("No candles to replay")

    core = SpotInventoryGridCore(cfg)
    sync = OrderSyncEngine(
        initial_backoff_ms=cfg.post_only_reject_backoff_ms,
        max_backoff_ms=cfg.max_reject_backoff_ms,
    )
    active: list[ActiveOrderView] = []
    seq = 0
    peak = float(cfg.budget_base * candles[0].open + cfg.budget_quote)
    max_dd = 0.0

    prev_close = candles[0].open
    core.ensure_p0(candles[0].open)

    for i, c in enumerate(candles):
        ts_ns = int(c.ts.timestamp() * 1_000_000_000)
        core.touch_day(c.ts, c.open, c.high)
        ref = prev_close

        desired = core.compute_desired_orders(ref, ref)
        plan = sync.plan(
            desired=desired,
            active=active,
            pending_cancel=set(),
            pending_submit={},
            now_ns=ts_ns,
        )
        if plan.to_cancel:
            cancel_set = set(plan.to_cancel)
            active = [a for a in active if a.client_order_id not in cancel_set]
            # Instantaneous cancel confirmation in simplified bar replay
            plan = sync.plan(
                desired=desired,
                active=active,
                pending_cancel=set(),
                pending_submit={},
                now_ns=ts_ns,
            )
        for d in plan.to_submit:
            # Post-only sanity check against reference price
            if (d.side == "SELL" and d.price <= ref) or (d.side == "BUY" and d.price >= ref):
                continue
            seq += 1
            active.append(
                ActiveOrderView(
                    client_order_id=f"R{seq:07d}",
                    side=d.side,
                    price=d.price,
                    qty=d.qty,
                    leaves_qty=d.qty,
                    tag=d.tag,
                    lot_id=d.lot_id,
                )
            )

        # Match resting orders against candle high/low (maker limit price)
        still_active: list[ActiveOrderView] = []
        for a in active:
            hit = (a.side == "SELL" and c.high >= a.price) or (
                a.side == "BUY" and c.low <= a.price
            )
            if hit:
                fee = a.qty * a.price * cfg.maker_fee
                core.apply_fill(
                    fill_id=f"F{a.client_order_id}",
                    side=a.side,
                    price=a.price,
                    qty=a.qty,
                    fee=fee,
                    ts=c.ts.isoformat(),
                    lot_id=a.lot_id,
                )
            else:
                still_active.append(a)
        active = still_active

        if core.completed:
            active = []

        mark = float(core.budget_base_remain * c.close + core.budget_quote_remain)
        if mark > peak:
            peak = mark
        if peak > 0:
            dd = mark / peak - 1.0
            if dd < max_dd:
                max_dd = dd
        prev_close = c.close

    last_px = candles[-1].close
    start_eq = cfg.budget_base * candles[0].open + cfg.budget_quote
    end_eq = core.budget_base_remain * last_px + core.budget_quote_remain
    hold_eq = cfg.budget_base * last_px + cfg.budget_quote
    return {
        "start": candles[0].ts.isoformat(),
        "end": candles[-1].ts.isoformat(),
        "bars": len(candles),
        "p0": str(core.p0),
        "last": str(last_px),
        "end_base": str(core.budget_base_remain),
        "end_quote": str(round(core.budget_quote_remain, 6)),
        "start_equity": str(round(start_eq, 6)),
        "end_equity": str(round(end_eq, 6)),
        "hold_equity": str(round(hold_eq, 6)),
        "vs_hold": str(round(end_eq - hold_eq, 6)),
        "sells": core.sell_fills,
        "buys": core.buy_fills,
        "total_sold_qty": str(core.total_sold_qty),
        "total_bought_qty": str(core.total_bought_qty),
        "realized_grid_pnl": str(round(core.realized_grid_pnl, 6)),
        "open_lots": len(core.lot_stack),
        "max_drawdown": round(max_dd, 6),
        "completed": core.completed,
        "fills": core.fills,
    }


def main(argv: list[str] | None = None) -> int:
    from datetime import timedelta

    p = argparse.ArgumentParser(description="Fast replay for spot_inventory_grid on 020 benchmark windows")
    p.add_argument("--config", required=True, help="Path to SpotInventoryGridConfig JSON")
    p.add_argument("--data", required=True, help="Path to PDDB_USDT-1m.feather or CSV")
    p.add_argument("--out", default=None, help="Optional directory to write summary.json & fills CSVs")
    args = p.parse_args(argv)

    cfg = SpotInventoryGridConfig.model_validate_json(Path(args.config).read_text(encoding="utf-8"))
    all_candles = load_candles(args.data)
    if not all_candles:
        raise SystemExit("No candles loaded")

    summary: dict[str, Any] = {}
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    last_ts = all_candles[-1].ts
    for name, (start, end) in BENCHMARK_WINDOWS.items():
        if start == "last_3d":
            cutoff = last_ts - timedelta(days=3)
            window = [c for c in all_candles if c.ts >= cutoff]
        else:
            window = load_candles(args.data, start=start, end=end)
        res = replay_candles(window, cfg)
        fills = res.pop("fills")
        summary[name] = res
        if out_dir and fills:
            with (out_dir / f"{name}_fills.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(fills[0].keys()))
                writer.writeheader()
                writer.writerows(fills)
        print(
            f"{name}: p0={res['p0']} last={res['last']} "
            f"eq={res['end_equity']} vs_hold={res['vs_hold']} "
            f"base={res['end_base']} quote={res['end_quote']} "
            f"sells={res['sells']} buys={res['buys']} pnl={res['realized_grid_pnl']} "
            f"dd={res['max_drawdown']:.4%} completed={res['completed']}"
        )

    if out_dir:
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
