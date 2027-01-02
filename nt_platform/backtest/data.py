"""Market data loader and spot instrument builder for nt-platform backtests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Candle:
    ts: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


def _parse_bound(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_candles(
    path: str | Path,
    start: str | None = None,
    end: str | None = None,
) -> list[Candle]:
    """Load real OHLCV candles from `.feather` or `.csv` into UTC `Candle` objects."""
    import pandas as pd

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Candle data file not found: {p}")

    if p.suffix.lower() == ".feather":
        df = pd.read_feather(p)
    elif p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        raise ValueError(f"Unsupported candle file extension: {p.suffix}")

    if "date" in df.columns:
        ts_col = "date"
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    elif "timestamp" in df.columns:
        ts_col = "timestamp"
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    elif "open_time" in df.columns:
        ts_col = "open_time"
        df[ts_col] = pd.to_datetime(df[ts_col], unit="ms", utc=True)
    else:
        raise ValueError(f"Missing timestamp column in {p}; found {list(df.columns)}")

    df = df.sort_values(ts_col).reset_index(drop=True)
    start_dt = _parse_bound(start)
    end_dt = _parse_bound(end)
    if start_dt is not None:
        df = df[df[ts_col] >= start_dt]
    if end_dt is not None:
        df = df[df[ts_col] < end_dt]

    candles: list[Candle] = []
    for row in df.itertuples(index=False):
        raw_ts = getattr(row, ts_col)
        ts = raw_ts.to_pydatetime() if hasattr(raw_ts, "to_pydatetime") else raw_ts
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        candles.append(
            Candle(
                ts=ts,
                open=Decimal(str(row.open)),
                high=Decimal(str(row.high)),
                low=Decimal(str(row.low)),
                close=Decimal(str(row.close)),
                volume=Decimal(str(row.volume)),
            )
        )
    return candles


def ensure_currency(code: str, precision: int = 8):
    """Return a registered NautilusTrader `Currency`, registering crypto symbols if absent."""
    from nautilus_trader.model.enums import CurrencyType
    from nautilus_trader.model.objects import Currency

    cur = Currency.from_internal_map(code)
    if cur is not None:
        return cur
    cur = Currency(
        code=code,
        precision=precision,
        iso4217=0,
        name=code,
        currency_type=CurrencyType.CRYPTO,
    )
    Currency.register(cur, overwrite=True)
    return cur


def make_spot_instrument(
    *,
    instrument_id_str: str,
    base_asset: str,
    quote_asset: str,
    price_precision: int = 2,
    size_precision: int = 2,
    tick_size: Decimal = Decimal("0.01"),
    qty_step: Decimal = Decimal("0.01"),
    min_qty: Decimal = Decimal("0.01"),
    min_notional: Decimal = Decimal("5.0"),
    maker_fee: Decimal = Decimal("0"),
    taker_fee: Decimal = Decimal("0.001"),
):
    """Construct a NautilusTrader `CurrencyPair` suitable for Binance Spot backtesting."""
    from nautilus_trader.model.identifiers import InstrumentId, Symbol
    from nautilus_trader.model.instruments import CurrencyPair
    from nautilus_trader.model.objects import Money, Price, Quantity

    base_cur = ensure_currency(base_asset, precision=8)
    quote_cur = ensure_currency(quote_asset, precision=8)
    inst_id = InstrumentId.from_str(instrument_id_str)
    raw_sym = inst_id.symbol.value

    return (
        CurrencyPair(
            instrument_id=inst_id,
            raw_symbol=Symbol(raw_sym),
            base_currency=base_cur,
            quote_currency=quote_cur,
            price_precision=price_precision,
            size_precision=size_precision,
            price_increment=Price.from_str(f"{tick_size:.{price_precision}f}"),
            size_increment=Quantity.from_str(f"{qty_step:.{size_precision}f}"),
            lot_size=None,
            max_quantity=Quantity.from_str(f"{Decimal('9222449'):.{size_precision}f}"),
            min_quantity=Quantity.from_str(f"{min_qty:.{size_precision}f}"),
            max_notional=None,
            min_notional=Money(min_notional, quote_cur),
            max_price=Price.from_str(f"{Decimal('10000'):.{price_precision}f}"),
            min_price=Price.from_str(f"{tick_size:.{price_precision}f}"),
            margin_init=Decimal("0"),
            margin_maint=Decimal("0"),
            maker_fee=maker_fee,
            taker_fee=taker_fee,
            ts_event=0,
            ts_init=0,
        ),
        base_cur,
        quote_cur,
    )


def candles_to_bars(
    candles: list[Candle],
    bar_type,
    price_precision: int = 2,
    size_precision: int = 2,
):
    from nautilus_trader.model.data import Bar
    from nautilus_trader.model.objects import Price, Quantity

    bars = []
    for c in candles:
        ts_ns = int(c.ts.timestamp() * 1_000_000_000)
        bars.append(
            Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{c.open:.{price_precision}f}"),
                high=Price.from_str(f"{c.high:.{price_precision}f}"),
                low=Price.from_str(f"{c.low:.{price_precision}f}"),
                close=Price.from_str(f"{c.close:.{price_precision}f}"),
                volume=Quantity.from_str(f"{c.volume:.{size_precision}f}"),
                ts_event=ts_ns,
                ts_init=ts_ns,
            )
        )
    return bars


def make_linear_perpetual(
    *,
    instrument_id_str: str,
    base_asset: str,
    quote_asset: str,
    price_precision: int = 1,
    size_precision: int = 3,
    tick_size: Decimal = Decimal("0.1"),
    qty_step: Decimal = Decimal("0.001"),
    min_qty: Decimal = Decimal("0.001"),
    min_notional: Decimal = Decimal("100"),
    maker_fee: Decimal = Decimal("0.0002"),
    taker_fee: Decimal = Decimal("0.0005"),
    leverage: int = 1,
):
    """Construct a linear USDT perpetual for Binance USDT-M backtests."""
    from nautilus_trader.model.identifiers import InstrumentId, Symbol
    from nautilus_trader.model.instruments import CryptoPerpetual
    from nautilus_trader.model.objects import Money, Price, Quantity

    base_cur = ensure_currency(base_asset, precision=8)
    quote_cur = ensure_currency(quote_asset, precision=8)
    inst_id = InstrumentId.from_str(instrument_id_str)
    margin = Decimal(1) / Decimal(max(1, leverage))
    tick = f"{tick_size:.{price_precision}f}"
    step = f"{qty_step:.{size_precision}f}"
    instrument = CryptoPerpetual(
        instrument_id=inst_id,
        raw_symbol=Symbol(inst_id.symbol.value),
        base_currency=base_cur,
        quote_currency=quote_cur,
        settlement_currency=quote_cur,
        is_inverse=False,
        price_precision=price_precision,
        size_precision=size_precision,
        price_increment=Price.from_str(tick),
        size_increment=Quantity.from_str(step),
        multiplier=Quantity.from_str("1"),
        lot_size=Quantity.from_str(step),
        max_quantity=Quantity.from_str(f"{Decimal('1000'):.{size_precision}f}"),
        min_quantity=Quantity.from_str(f"{min_qty:.{size_precision}f}"),
        max_notional=None,
        min_notional=Money(min_notional, quote_cur),
        max_price=Price.from_str(f"{Decimal('1000000'):.{price_precision}f}"),
        min_price=Price.from_str(tick),
        margin_init=margin,
        margin_maint=margin / Decimal(2),
        maker_fee=maker_fee,
        taker_fee=taker_fee,
        ts_event=0,
        ts_init=0,
    )
    return instrument, quote_cur
