# nt-platform — NautilusTrader 多策略共享底座

基于本机 `bots/.venv`（`nautilus_trader v1.231.0`）的轻量多策略运行与回测底座。

- **职责边界**：沉淀通用 `TradingNode` 组装、两阶段撤换订单同步器（`OrderSyncEngine`）、SQLite WAL 持久化、原子状态发布（`state.latest.json` / `actions.jsonl` / `control.json`）、以及 `BacktestEngine` 现货回测入口。
- **独立仓隔离**：不修改 `bots/apg/` 与 `quant/freqtrade/`。

## 目录结构

```text
nt-platform/
├── nt_platform/
│   ├── registry.py           # 策略注册表
│   ├── runtime/
│   │   ├── node.py           # 通用 TradingNode 实盘/测试网启动器
│   │   ├── order_sync.py     # 多挂单 diff + 分边两阶段撤换 + Post-Only 拒单退避
│   │   ├── state.py          # 原子快照 / 动作流 / fail-closed 控制文件
│   │   └── store.py          # SQLite WAL（kv_state / 幂等 fills / events）
│   └── backtest/
│       ├── data.py           # .feather / .csv 加载与 CurrencyPair 构建
│       └── runner.py         # 统一 BacktestEngine 现货回测器
├── strategies/
│   ├── spot_inventory_grid/  # PDDB/USDT 现货库存网格（多档铺网 + LIFO 回补栈）
│   └── trailing_martingale/  # 多头 trailing martingale（读 Passivbot v8 JSON）
├── configs/
│   ├── spot_inventory_grid.example.json
│   └── trailing_martingale.example.json
└── tests/
```

## 常用命令（在 `bots/` 下执行）

```bash
# 安装 editable（复用 bots/.venv）
.venv/bin/pip3 install --no-build-isolation --no-deps -e nt-platform

# 跑单测与 Nautilus 集成测试
.venv/bin/pytest -q nt-platform/tests

# 快速多窗口回放（与 020 历史口径对照）
.venv/bin/python -m strategies.spot_inventory_grid.replay \
  --config nt-platform/configs/spot_inventory_grid.example.json \
  --data backtest-lab/data/PDDBUSDT/bars-1m.feather

# Nautilus BacktestEngine 回测（与实盘共用同一 Strategy 类）
.venv/bin/python -m nt_platform.backtest.runner \
  --strategy spot_inventory_grid \
  --config nt-platform/configs/spot_inventory_grid.example.json \
  --data backtest-lab/data/PDDBUSDT/bars-1m.feather \
  --start 2026-11-19 --end 2026-11-23

# USDT-M 多头 trailing martingale。配置用 Passivbot v8 JSON，部署文件留在私有运维仓，不要拷进本仓。
# 回撤权重为 0 时是单档网格加仓/止盈；空头、解套、HSL、多币 forager 会直接拒绝启动。
.venv/bin/python -m nt_platform.backtest.runner \
  --strategy trailing_martingale \
  --config /path/to/trailing_martingale.json \
  --data backtest-lab/data/BTCUSDT/bars-1m.feather

# 币安现货模拟盘（demo / testnet）或实盘（live）；密钥仅走环境变量，真实配置放仓库外
# --env demo 连 https://demo-api.binance.com（兼容 BINANCE_TESTNET_API_KEY/SECRET）
# --env testnet 连 https://testnet.binance.vision
export BINANCE_SPOT_DEMO_API_KEY="..."
export BINANCE_SPOT_DEMO_API_SECRET="..."
.venv/bin/python -m nt_platform.runtime.node \
  --strategy spot_inventory_grid \
  --config ~/my-pddb-spot-grid.json \
  --env demo \
  --data-dir nt-platform/runtime/demo \
  --dry-run
```

## 新增策略标准流程

1. 在 `strategies/<name>/` 新建 `config.py`、`core.py`、`strategy.py`、`__init__.py`（提供 `register()`）。
2. 在 `nt_platform/registry.py` 的 `_ensure_builtins()` 中调用该插件的 `register()`。
3. 复用 `nt_platform.runtime.node` 与 `nt_platform.backtest.runner` 即可直接回测与实盘。
