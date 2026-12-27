"""Spot inventory grid strategy plugin registration."""

from __future__ import annotations


def register() -> None:
    from nt_platform.registry import StrategySpec, register_strategy
    from strategies.spot_inventory_grid.config import SpotInventoryGridConfig
    from strategies.spot_inventory_grid.strategy import (
        SpotInventoryGridNautilusConfig,
        SpotInventoryGridStrategy,
    )

    register_strategy(
        StrategySpec(
            name="spot_inventory_grid",
            config_cls=SpotInventoryGridConfig,
            strategy_cls=SpotInventoryGridStrategy,
            strategy_config_cls=SpotInventoryGridNautilusConfig,
            account_type="SPOT",
        )
    )
