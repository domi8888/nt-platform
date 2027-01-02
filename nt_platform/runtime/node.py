"""Generic NautilusTrader v1.231.0 live & testnet TradingNode launcher."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from nt_platform.registry import get_strategy, list_strategies


def _read_secret(var_names: tuple[str, ...]) -> str | None:
    """Resolve secret from inline env var or matching `*_FILE` env var (for systemd Ed25519 PEMs)."""
    for name in var_names:
        val = os.getenv(name)
        if val:
            return val
        file_path = os.getenv(f"{name}_FILE")
        if file_path:
            p = Path(file_path).expanduser()
            if not p.exists():
                raise RuntimeError(f"Secret file from {name}_FILE not found: {p}")
            content = p.read_text(encoding="utf-8").strip()
            if content:
                return content
    return None


def _resolve_api_creds(account_type: str, env_mode: str) -> tuple[str, str]:
    if account_type == "SPOT":
        if env_mode == "demo":
            key = (
                os.getenv("BINANCE_SPOT_DEMO_API_KEY")
                or os.getenv("BINANCE_DEMO_API_KEY")
                or os.getenv("BINANCE_TESTNET_API_KEY")
            )
            secret = _read_secret(
                ("BINANCE_SPOT_DEMO_API_SECRET", "BINANCE_DEMO_API_SECRET", "BINANCE_TESTNET_API_SECRET")
            )
            hint = (
                "BINANCE_SPOT_DEMO_API_KEY/SECRET(_FILE) "
                "(or BINANCE_DEMO_API_KEY/SECRET(_FILE), BINANCE_TESTNET_API_KEY/SECRET(_FILE))"
            )
        elif env_mode == "testnet":
            key = os.getenv("BINANCE_SPOT_TESTNET_API_KEY") or os.getenv("BINANCE_TESTNET_API_KEY")
            secret = _read_secret(("BINANCE_SPOT_TESTNET_API_SECRET", "BINANCE_TESTNET_API_SECRET"))
            hint = "BINANCE_SPOT_TESTNET_API_KEY/SECRET(_FILE) (or BINANCE_TESTNET_API_KEY/SECRET(_FILE))"
        else:
            key = os.getenv("BINANCE_SPOT_API_KEY") or os.getenv("BINANCE_API_KEY")
            secret = _read_secret(("BINANCE_SPOT_API_SECRET", "BINANCE_API_SECRET"))
            hint = "BINANCE_SPOT_API_KEY/SECRET(_FILE) (or BINANCE_API_KEY/SECRET(_FILE))"
    else:
        if env_mode == "demo":
            key = os.getenv("BINANCE_DEMO_API_KEY") or os.getenv("BINANCE_TESTNET_API_KEY")
            secret = _read_secret(("BINANCE_DEMO_API_SECRET", "BINANCE_TESTNET_API_SECRET"))
            hint = "BINANCE_DEMO_API_KEY/SECRET(_FILE) (or BINANCE_TESTNET_API_KEY/SECRET(_FILE))"
        elif env_mode == "testnet":
            key = os.getenv("BINANCE_TESTNET_API_KEY")
            secret = _read_secret(("BINANCE_TESTNET_API_SECRET",))
            hint = "BINANCE_TESTNET_API_KEY/SECRET(_FILE)"
        else:
            key = os.getenv("BINANCE_API_KEY")
            secret = _read_secret(("BINANCE_API_SECRET",))
            hint = "BINANCE_API_KEY/SECRET(_FILE)"
    if not key or not secret:
        raise RuntimeError(f"Missing required environment variables: {hint}")
    return key, secret


def build_live_node(
    strategy_name: str,
    config_path: Path,
    env_mode: str,
    data_dir: Path,
    *,
    dry_run: bool = False,
):
    from nautilus_trader.adapters.binance import (
        BINANCE,
        BinanceAccountType,
        BinanceDataClientConfig,
        BinanceExecClientConfig,
        BinanceInstrumentProviderConfig,
        BinanceLiveDataClientFactory,
        BinanceLiveExecClientFactory,
    )
    from nautilus_trader.adapters.binance.common.symbol import BinanceSymbol
    from nautilus_trader.adapters.binance.common.enums import BinanceEnvironment
    from nautilus_trader.config import (
        CacheConfig,
        LiveDataEngineConfig,
        LiveExecEngineConfig,
        LoggingConfig,
        TradingNodeConfig,
    )
    from nautilus_trader.live.node import TradingNode
    from nautilus_trader.model.identifiers import ClientId, InstrumentId, TraderId

    spec = get_strategy(strategy_name)
    cfg = spec.config_cls.model_validate_json(config_path.read_text(encoding="utf-8"))
    instrument_id = InstrumentId.from_str(getattr(cfg, "instrument_id"))
    strategy_id = getattr(cfg, "strategy_id", strategy_name)

    env_map = {
        "demo": BinanceEnvironment.DEMO,
        "testnet": BinanceEnvironment.TESTNET,
        "live": BinanceEnvironment.LIVE,
    }
    if env_mode not in env_map:
        raise ValueError(f"Unsupported env_mode: {env_mode!r}; expected one of demo, testnet, live")
    nt_env = env_map[env_mode]
    binance_account_type = (
        BinanceAccountType.SPOT if spec.account_type == "SPOT" else BinanceAccountType.USDT_FUTURES
    )
    api_key, api_secret = _resolve_api_creds(spec.account_type, env_mode)
    futures_leverages = None
    if spec.account_type != "SPOT":
        raw_symbol = instrument_id.symbol.value.removesuffix("-PERP")
        futures_leverages = {BinanceSymbol(raw_symbol): int(getattr(cfg, "leverage", 1) or 1)}

    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir = data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    trader_tag = f"NTP-{spec.account_type}-{env_mode.upper()}-001"

    node_config = TradingNodeConfig(
        trader_id=TraderId(trader_tag),
        logging=LoggingConfig(
            log_level="INFO",
            log_level_file="INFO",
            log_directory=str(log_dir),
            log_file_name=f"{strategy_id}.log",
            log_colors=True,
            use_pyo3=True,
        ),
        data_engine=LiveDataEngineConfig(
            external_clients=[ClientId(BINANCE)],
        ),
        exec_engine=LiveExecEngineConfig(
            reconciliation=True,
            reconciliation_lookback_mins=10080,
            open_check_interval_secs=15.0,
            open_check_open_only=True,
            open_check_lookback_mins=43200,
            graceful_shutdown_on_exception=True,
        ),
        cache=CacheConfig(
            timestamps_as_iso8601=True,
            flush_on_start=False,
        ),
        data_clients={
            BINANCE: BinanceDataClientConfig(
                api_key=api_key,
                api_secret=api_secret,
                account_type=binance_account_type,
                environment=nt_env,
                instrument_provider=BinanceInstrumentProviderConfig(
                    load_ids=frozenset([instrument_id]),
                    query_commission_rates=True,
                ),
            ),
        },
        exec_clients={
            BINANCE: BinanceExecClientConfig(
                api_key=api_key,
                api_secret=api_secret,
                account_type=binance_account_type,
                environment=nt_env,
                instrument_provider=BinanceInstrumentProviderConfig(
                    load_ids=frozenset([instrument_id]),
                    query_commission_rates=True,
                ),
                use_reduce_only=(spec.account_type != "SPOT"),
                futures_leverages=futures_leverages,
                max_retries=3,
                retry_delay_initial_ms=500,
                retry_delay_max_ms=5000,
                log_rejected_due_post_only_as_warning=True,
            ),
        },
        timeout_connection=30.0,
        timeout_reconciliation=15.0,
        timeout_portfolio=10.0,
        timeout_disconnection=10.0,
        timeout_post_stop=5.0,
    )

    node = TradingNode(config=node_config)
    strat = spec.strategy_cls(
        config=spec.strategy_config_cls(
            config_path=str(config_path.resolve()),
            data_dir=str(data_dir.resolve()),
            env_name=env_mode,
            dry_run=dry_run,
            is_backtest=False,
        )
    )
    node.trader.add_strategy(strat)
    node.add_data_client_factory(BINANCE, BinanceLiveDataClientFactory)
    node.add_exec_client_factory(BINANCE, BinanceLiveExecClientFactory)
    node.build()
    return node


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run an nt-platform strategy on Binance via NautilusTrader")
    p.add_argument("--strategy", required=True, help=f"Strategy name ({', '.join(list_strategies())})")
    p.add_argument("--config", required=True, help="Path to strategy JSON config (outside repo)")
    p.add_argument("--env", choices=["demo", "testnet", "live"], default="demo")
    p.add_argument("--data-dir", required=True, help="Directory for state.db, state.latest.json, actions.jsonl")
    p.add_argument("--dry-run", action="store_true", help="Connect & run strategy without submitting orders")
    args = p.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        return 1

    node = build_live_node(
        args.strategy,
        cfg_path,
        args.env,
        Path(args.data_dir),
        dry_run=args.dry_run,
    )
    try:
        node.run()
    finally:
        node.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
