"""Trailing martingale strategy plugin registration."""

from __future__ import annotations


def register() -> None:
    from nt_platform.registry import StrategySpec, register_strategy
    from strategies.trailing_martingale.config import TrailingMartingaleConfig
    from strategies.trailing_martingale.strategy import (
        TrailingMartingaleNautilusConfig,
        TrailingMartingaleStrategy,
    )

    register_strategy(
        StrategySpec(
            name="trailing_martingale",
            config_cls=TrailingMartingaleConfig,
            strategy_cls=TrailingMartingaleStrategy,
            strategy_config_cls=TrailingMartingaleNautilusConfig,
            account_type="USDT_FUTURES",
        )
    )
