"""Strategy plugin registry for nt-platform."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class StrategySpec:
    name: str
    config_cls: type[BaseModel]
    strategy_cls: type[Any]
    strategy_config_cls: type[Any]
    account_type: str  # "SPOT" | "USDT_FUTURES"


_REGISTRY: dict[str, StrategySpec] = {}
_BUILTINS_LOADED = False


def register_strategy(spec: StrategySpec) -> None:
    _REGISTRY[spec.name] = spec


def _ensure_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    # Import built-in strategy plugins so they self-register.
    from strategies.spot_inventory_grid import register as _reg_spot_grid
    from strategies.trailing_martingale import register as _reg_trailing

    _reg_spot_grid()
    _reg_trailing()


def get_strategy(name: str) -> StrategySpec:
    _ensure_builtins()
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown strategy {name!r}. Available: {available}")
    return _REGISTRY[name]


def list_strategies() -> list[str]:
    _ensure_builtins()
    return sorted(_REGISTRY)
