"""Pydantic configuration model for spot_inventory_grid."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class SpotInventoryGridConfig(BaseModel):
    strategy: Literal["spot_inventory_grid"] = "spot_inventory_grid"
    strategy_id: str = "pddb-spot-grid"
    instrument_id: str = "PDDBUSDT.BINANCE"
    base_asset: str = "PDDB"
    quote_asset: str = "USDT"

    # Explicit budget isolation (no borrowing, never touches balances beyond quota)
    budget_base: Decimal = Field(default=Decimal("10"), gt=Decimal("0"))
    budget_quote: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))

    # Grid anchor & regime parameters
    p0: Decimal | None = Field(default=None, gt=Decimal("0"))
    min_sell_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    sell_out_span: Decimal = Field(default=Decimal("10"), gt=Decimal("0"))
    step: Decimal = Field(default=Decimal("0.10"), gt=Decimal("0"))
    rip_day_up: Decimal = Field(default=Decimal("4.0"), gt=Decimal("0"))
    rip_step: Decimal = Field(default=Decimal("0.20"), gt=Decimal("0"))

    # Multi-level quoting depths
    max_sell_levels: int = Field(default=5, ge=1, le=50)
    max_buy_levels: int = Field(default=3, ge=0, le=50)

    # Exchange precision & filter constraints (PDDB/USDT Binance Spot defaults)
    price_precision: int = Field(default=2, ge=0, le=8)
    size_precision: int = Field(default=2, ge=0, le=8)
    tick_size: Decimal = Field(default=Decimal("0.01"), gt=Decimal("0"))
    qty_step: Decimal = Field(default=Decimal("0.01"), gt=Decimal("0"))
    min_qty: Decimal = Field(default=Decimal("0.06"), gt=Decimal("0"))
    min_notional: Decimal = Field(default=Decimal("5.0"), gt=Decimal("0"))

    # Fee model (Maker 0% on PDDB/USDT promo; configurable for other pairs)
    maker_fee: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    taker_fee: Decimal = Field(default=Decimal("0.001"), ge=Decimal("0"))

    # Execution safety
    post_only_reject_backoff_ms: int = Field(default=500, ge=0)
    max_reject_backoff_ms: int = Field(default=5000, ge=0)
    cancel_all_on_stop: bool = True
