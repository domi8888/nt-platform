"""Passivbot v8 trailing-martingale config loader.

The deployment JSON stays outside this repo. This model reads that shape
(and ignores account names and other unused keys) plus optional instrument
fields for the Nautilus adapter.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from strategies.trailing_martingale.core import (
    CloseSpec,
    CooldownSpec,
    EntrySpec,
    ExchangeSpec,
    RiskSpec,
    SideSpec,
    TrailingMartingaleParams,
)


class _Loose(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ApprovedCoins(_Loose):
    long: list[str] = Field(default_factory=list)
    short: list[str] = Field(default_factory=list)


class LiveCfg(_Loose):
    approved_coins: ApprovedCoins = Field(default_factory=ApprovedCoins)
    hedge_mode: bool = False
    market_order_near_touch_threshold: float = 0.0
    market_orders_allowed: bool = True
    strategy_kind: str = "trailing_martingale"
    time_in_force: str = "post_only"
    leverage: int = 1
    balance_override: float | None = None
    filter_by_min_effective_cost: bool = False


class EntryCooldown(_Loose):
    base_duration_minutes: float = 0.0
    max_duration_minutes: float | None = None
    min_duration_minutes: float = 0.0
    weights_minutes: dict[str, float] = Field(default_factory=dict)


class ForagerCfg(_Loose):
    unilateralness_ema_span_1m: float = 60.0


class HslCfg(_Loose):
    enabled: bool = False


class RiskCfg(_Loose):
    n_positions: float = 0.0
    total_wallet_exposure_limit: float = 0.0
    total_exposure_entry_gate_enabled: bool = False
    total_exposure_enforcer_enabled: bool = False
    total_exposure_enforcer_threshold: float = 1.0
    position_exposure_enforcer_enabled: bool = False
    we_excess_allowance_pct: float = 0.0


class TmEntry(_Loose):
    double_down_factor: float = 0.0
    ema_gate_mode: str = "initial"
    ema_span_0: float = 60.0
    ema_span_1: float = 240.0
    initial_ema_dist: float = 0.0
    initial_qty_pct: float = 0.0
    retracement_base_pct: float = 0.0
    retracement_volatility_1h_weight: float = 0.0
    retracement_volatility_1m_weight: float = 0.0
    retracement_we_weight: float = 0.0
    threshold_base_pct: float = 0.0
    threshold_volatility_1h_weight: float = 0.0
    threshold_volatility_1m_weight: float = 0.0
    threshold_we_weight: float = 0.0


class TmClose(_Loose):
    per_lot_tp_markup_pct: float = 0.0
    per_lot_tp_max_age_minutes: float = 0.0
    qty_pct: float = 1.0
    retracement_base_pct: float = 0.0
    retracement_volatility_1h_weight: float = 0.0
    retracement_volatility_1m_weight: float = 0.0
    threshold_base_pct: float = 0.0
    threshold_volatility_1h_weight: float = 0.0
    threshold_volatility_1m_weight: float = 0.0
    threshold_we_weight: float = 0.0


class TmBlock(_Loose):
    close: TmClose = Field(default_factory=TmClose)
    entry: TmEntry = Field(default_factory=TmEntry)
    volatility_ema_span_1h: float = 24.0
    volatility_ema_span_1m: float = 60.0


class StrategyBlock(_Loose):
    trailing_martingale: TmBlock = Field(default_factory=TmBlock)


class UnstuckCfg(_Loose):
    enabled: bool = False


class SideBlock(_Loose):
    entry_cooldown: EntryCooldown = Field(default_factory=EntryCooldown)
    forager: ForagerCfg = Field(default_factory=ForagerCfg)
    hsl: HslCfg = Field(default_factory=HslCfg)
    risk: RiskCfg = Field(default_factory=RiskCfg)
    strategy: StrategyBlock = Field(default_factory=StrategyBlock)
    unstuck: UnstuckCfg = Field(default_factory=UnstuckCfg)


class BotBlock(_Loose):
    long: SideBlock = Field(default_factory=SideBlock)
    short: SideBlock = Field(default_factory=SideBlock)


class TrailingMartingaleConfig(_Loose):
    """Passivbot v8 document plus instrument fields for Binance USDT-M."""

    config_version: str | None = None
    live: LiveCfg = Field(default_factory=LiveCfg)
    bot: BotBlock = Field(default_factory=BotBlock)
    strategy_id: str = "trailing-martingale"
    instrument_id: str = "BTCUSDT-PERP.BINANCE"
    base_asset: str = "BTC"
    quote_asset: str = "USDT"
    price_precision: int = 1
    size_precision: int = 3
    tick_size: Decimal = Decimal("0.1")
    qty_step: Decimal = Decimal("0.001")
    min_qty: Decimal = Decimal("0.001")
    min_notional: Decimal = Decimal("100")
    maker_fee: Decimal = Decimal("0.0002")
    taker_fee: Decimal = Decimal("0.0005")
    post_only_reject_backoff_ms: int = 500
    max_reject_backoff_ms: int = 5000
    cancel_all_on_stop: bool = True

    @property
    def leverage(self) -> int:
        return max(1, int(self.live.leverage))

    def unsupported_reasons(self) -> list[str]:
        """Features this port does not trade. Empty means the file can run."""
        reasons: list[str] = []
        if self.live.strategy_kind != "trailing_martingale":
            reasons.append(f"strategy_kind {self.live.strategy_kind!r} is not trailing_martingale")
        if self.live.hedge_mode:
            reasons.append("hedge_mode is not implemented")
        if self.live.filter_by_min_effective_cost:
            reasons.append("filter_by_min_effective_cost is not implemented")
        coins = [c.upper() for c in self.live.approved_coins.long]
        if len(coins) > 1:
            reasons.append("forager coin selection is not implemented")
        if coins and coins != ["BTC"] and self.instrument_id == "BTCUSDT-PERP.BINANCE":
            reasons.append("non-BTC configs must set instrument_id and tick/qty explicitly")
        short = self.bot.short
        if short.risk.n_positions > 0 and short.risk.total_wallet_exposure_limit > 0:
            reasons.append("short side is not implemented")
        long = self.bot.long
        if long.unstuck.enabled:
            reasons.append("unstuck is not implemented")
        if long.hsl.enabled:
            reasons.append("hsl is not implemented")
        if long.risk.position_exposure_enforcer_enabled:
            reasons.append("position exposure enforcer is not implemented")
        if long.risk.total_exposure_enforcer_enabled:
            reasons.append("total exposure enforcer is not implemented")
        close = long.strategy.trailing_martingale.close
        if close.per_lot_tp_markup_pct > 0 or close.per_lot_tp_max_age_minutes > 0:
            reasons.append("per-lot take profit is not implemented")
        return reasons

    def to_params(self) -> TrailingMartingaleParams:
        side = self.bot.long
        tm = side.strategy.trailing_martingale
        entry = tm.entry
        close = tm.close
        weights = side.entry_cooldown.weights_minutes
        n_positions = int(round(side.risk.n_positions))
        return TrailingMartingaleParams(
            side=SideSpec(
                entry=EntrySpec(
                    ema_span_0=entry.ema_span_0,
                    ema_span_1=entry.ema_span_1,
                    double_down_factor=entry.double_down_factor,
                    ema_gate_mode=entry.ema_gate_mode.strip().lower(),
                    initial_ema_dist=entry.initial_ema_dist,
                    initial_qty_pct=entry.initial_qty_pct,
                    threshold_base_pct=entry.threshold_base_pct,
                    threshold_we_weight=entry.threshold_we_weight,
                    threshold_volatility_1h_weight=entry.threshold_volatility_1h_weight,
                    threshold_volatility_1m_weight=entry.threshold_volatility_1m_weight,
                    retracement_base_pct=entry.retracement_base_pct,
                    retracement_volatility_1h_weight=entry.retracement_volatility_1h_weight,
                    retracement_volatility_1m_weight=entry.retracement_volatility_1m_weight,
                    retracement_we_weight=entry.retracement_we_weight,
                ),
                close=CloseSpec(
                    qty_pct=close.qty_pct,
                    threshold_base_pct=close.threshold_base_pct,
                    threshold_we_weight=close.threshold_we_weight,
                    threshold_volatility_1h_weight=close.threshold_volatility_1h_weight,
                    threshold_volatility_1m_weight=close.threshold_volatility_1m_weight,
                    retracement_base_pct=close.retracement_base_pct,
                    retracement_volatility_1h_weight=close.retracement_volatility_1h_weight,
                    retracement_volatility_1m_weight=close.retracement_volatility_1m_weight,
                ),
                risk=RiskSpec(
                    n_positions=n_positions,
                    total_wallet_exposure_limit=side.risk.total_wallet_exposure_limit,
                    entry_gate_enabled=side.risk.total_exposure_entry_gate_enabled,
                    entry_gate_threshold=side.risk.total_exposure_enforcer_threshold,
                    we_excess_allowance_pct=side.risk.we_excess_allowance_pct,
                ),
                cooldown=CooldownSpec(
                    base_minutes=side.entry_cooldown.base_duration_minutes,
                    min_minutes=side.entry_cooldown.min_duration_minutes,
                    max_minutes=side.entry_cooldown.max_duration_minutes,
                    exposure_weight=float(weights.get("exposure_ratio", 0.0)),
                    adverse_weight=float(weights.get("adverse_directionality", 0.0)),
                    unilateralness_span=side.forager.unilateralness_ema_span_1m,
                ),
                volatility_ema_span_1m=tm.volatility_ema_span_1m,
                volatility_ema_span_1h=tm.volatility_ema_span_1h,
            ),
            exchange=ExchangeSpec(
                price_step=float(self.tick_size),
                qty_step=float(self.qty_step),
                min_qty=float(self.min_qty),
                min_cost=float(self.min_notional),
            ),
            market_orders_allowed=self.live.market_orders_allowed,
            market_order_near_touch_threshold=self.live.market_order_near_touch_threshold,
            balance_override=self.live.balance_override,
        )
