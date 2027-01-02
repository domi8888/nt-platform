"""Smoke test: the futures runner starts and can open a long. Candles are synthetic."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("nautilus_trader")

from nt_platform.backtest.runner import run_futures_backtest


def test_futures_backtest_opens_a_long(tmp_path: Path):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "trailing_martingale.example.json"
    data = tmp_path / "bars.csv"
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with data.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["timestamp", "open", "high", "low", "close", "volume"])
        writer.writeheader()
        for i in range(8):
            ts = start + timedelta(minutes=i)
            writer.writerow(
                {
                    "timestamp": ts.isoformat(),
                    "open": "100",
                    "high": "100.2",
                    "low": "99.8",
                    "close": "100",
                    "volume": "1",
                }
            )
    summary = run_futures_backtest(
        "trailing_martingale",
        cfg,
        data,
        out_dir=tmp_path / "out",
        log_level="ERROR",
    )
    assert summary["bars"] == 8
    assert summary["fills"] >= 1
    assert summary["position_size"] > 0
