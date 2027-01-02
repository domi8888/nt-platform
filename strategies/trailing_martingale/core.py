"""Long-only trailing martingale, matching Passivbot's grid path.

Retracement above zero switches that side to the trailing trigger. This
config's retracement is zero, so entries and closes are single grid orders:
one bid under the EMA band (or under the position, widened by volatility),
and one ask above the position. Short, unstuck, HSL, forager ranking and
the exposure enforcers are not implemented; the config loader rejects them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _dump_float(value: float) -> float | None:
    return float(value) if _finite(value) else None


def _load_float(value: float | None, default: float) -> float:
    if value is None or not _finite(float(value)):
        return default
    return float(value)


def round_half_away(value: float) -> float:
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def round_step(value: float, step: float, mode: str) -> float:
    if step <= 0 or not _finite(value):
        return value
    units = value / step
    nearest = round_half_away(units)
    if abs(value - nearest * step) <= step * 1e-8:
        units = float(nearest)
    if mode == "nearest":
        count = round_half_away(units)
    elif mode == "floor":
        count = math.floor(units + 1e-9)
    elif mode == "ceil":
        count = math.ceil(units - 1e-9)
    else:
        raise ValueError(mode)
    return count * step


def round_price_distance(base: float, distance: float, step: float, mode: str) -> float:
    return round_step(base * (1.0 + distance), step, mode)


def cost_to_qty(cost: float, price: float, c_mult: float = 1.0) -> float:
    if price > 0:
        return abs(cost) / price / c_mult
    return 0.0


def wallet_exposure(balance: float, size: float, price: float, c_mult: float = 1.0) -> float:
    if balance <= 0 or size == 0 or price <= 0:
        return 0.0
    return abs(size) * price * c_mult / balance


def new_position(
    size: float,
    price: float,
    qty: float,
    fill_price: float,
    step: float,
) -> tuple[float, float]:
    if qty == 0:
        return size, price
    if size == 0:
        return qty, fill_price
    new_size = round_step(size + qty, step, "nearest")
    if new_size == 0:
        return 0.0, 0.0
    old_price = 0.0 if not _finite(price) else price
    new_price = old_price * (size / new_size) + fill_price * (qty / new_size)
    return new_size, new_price


def interpolate(x: float, xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or not xs:
        raise ValueError("xs and ys must be the same non-empty length")
    result = 0.0
    for i, y in enumerate(ys):
        term = y
        for j, other in enumerate(xs):
            if i == j:
                continue
            denom = xs[i] - other
            if denom == 0:
                return y
            term *= (x - other) / denom
        result += term
    return result


def warmup_returns(span: float) -> int:
    if not _finite(span) or span < 1:
        return 0
    return int(math.ceil(span * 20.0))


def signed_unilateralness(closes: list[float], span: float) -> float | None:
    """Exponentially weighted sign of log returns over a 20-span window."""
    n = warmup_returns(span)
    if n <= 0 or len(closes) < n + 1:
        return None
    window = closes[-(n + 1) :]
    alpha = 2.0 / (span + 1.0)
    mean = 0.0
    square = 0.0
    for prev, cur in zip(window, window[1:]):
        if prev <= 0 or cur <= 0:
            return None
        ret = math.log(cur) - math.log(prev)
        mean += alpha * (ret - mean)
        square += alpha * (ret * ret - square)
    if square == 0:
        return 0.0
    return max(-1.0, min(1.0, mean / math.sqrt(square)))


class AdjustedEma:
    """Passivbot adjusted EMA: alpha-weighted numerator and denominator."""

    def __init__(self) -> None:
        self.num = 0.0
        self.den = 0.0

    def update(self, value: float, span: float) -> float:
        if not _finite(value):
            return self.value
        alpha = 2.0 / (span + 1.0) if span and span > 0 else 0.0
        if alpha <= 0 or not _finite(alpha):
            return self.value
        one = 1.0 - alpha
        new_num = alpha * value + one * self.num
        new_den = alpha + one * self.den
        if not _finite(new_den) or new_den <= 1e-300:
            self.num = alpha * value
            self.den = alpha
            return value
        self.num = new_num
        self.den = new_den
        return new_num / new_den

    @property
    def value(self) -> float:
        if self.den > 0:
            return self.num / self.den
        return float("nan")

    def state(self) -> list[float]:
        return [self.num, self.den]

    def load(self, raw: list[float] | None) -> None:
        if raw and len(raw) == 2:
            self.num, self.den = float(raw[0]), float(raw[1])


@dataclass
class TrailingBundle:
    min_since_open: float = math.inf
    max_since_min: float = 0.0
    max_since_open: float = 0.0
    min_since_max: float = math.inf

    def reset(self) -> None:
        self.min_since_open = math.inf
        self.max_since_min = 0.0
        self.max_since_open = 0.0
        self.min_since_max = math.inf

    def update(self, high: float, low: float, close: float) -> None:
        if not (_finite(high) and _finite(low) and _finite(close)):
            return
        if low < self.min_since_open:
            self.min_since_open = low
            self.max_since_min = close
        else:
            self.max_since_min = max(self.max_since_min, high)
        if high > self.max_since_open:
            self.max_since_open = high
            self.min_since_max = close
        else:
            self.min_since_max = min(self.min_since_max, low)

    def state(self) -> dict[str, float | None]:
        return {
            "min_since_open": _dump_float(self.min_since_open),
            "max_since_min": _dump_float(self.max_since_min),
            "max_since_open": _dump_float(self.max_since_open),
            "min_since_max": _dump_float(self.min_since_max),
        }

    def load(self, raw: dict | None) -> None:
        if not raw:
            return
        self.min_since_open = _load_float(raw.get("min_since_open"), math.inf)
        self.max_since_min = _load_float(raw.get("max_since_min"), 0.0)
        self.max_since_open = _load_float(raw.get("max_since_open"), 0.0)
        self.min_since_max = _load_float(raw.get("min_since_max"), math.inf)


@dataclass(frozen=True)
class EntrySpec:
    ema_span_0: float
    ema_span_1: float
    double_down_factor: float
    ema_gate_mode: str
    initial_ema_dist: float
    initial_qty_pct: float
    threshold_base_pct: float
    threshold_we_weight: float
    threshold_volatility_1h_weight: float
    threshold_volatility_1m_weight: float
    retracement_base_pct: float
    retracement_volatility_1h_weight: float
    retracement_volatility_1m_weight: float
    retracement_we_weight: float

    def gates_initial(self) -> bool:
        return self.ema_gate_mode in {"initial", "all"}

    def gates_reentry(self) -> bool:
        return self.ema_gate_mode in {"reentry", "all"}


@dataclass(frozen=True)
class CloseSpec:
    qty_pct: float
    threshold_base_pct: float
    threshold_we_weight: float
    threshold_volatility_1h_weight: float
    threshold_volatility_1m_weight: float
    retracement_base_pct: float
    retracement_volatility_1h_weight: float
    retracement_volatility_1m_weight: float


@dataclass(frozen=True)
class RiskSpec:
    n_positions: int
    total_wallet_exposure_limit: float
    entry_gate_enabled: bool
    entry_gate_threshold: float
    we_excess_allowance_pct: float


@dataclass(frozen=True)
class CooldownSpec:
    base_minutes: float
    min_minutes: float
    max_minutes: float | None
    exposure_weight: float
    adverse_weight: float
    unilateralness_span: float


@dataclass(frozen=True)
class ExchangeSpec:
    price_step: float
    qty_step: float
    min_qty: float
    min_cost: float
    c_mult: float = 1.0


@dataclass(frozen=True)
class SideSpec:
    entry: EntrySpec
    close: CloseSpec
    risk: RiskSpec
    cooldown: CooldownSpec
    volatility_ema_span_1m: float
    volatility_ema_span_1h: float


@dataclass(frozen=True)
class TrailingMartingaleParams:
    side: SideSpec
    exchange: ExchangeSpec
    market_orders_allowed: bool = True
    market_order_near_touch_threshold: float = 0.0
    balance_override: float | None = None


@dataclass(frozen=True)
class OrderIntent:
    side: str
    qty: float
    price: float
    market: bool
    tag: str
    reduce_only: bool


def dynamic_multiplier(
    vol_1m: float,
    vol_1h: float,
    w_1m: float,
    w_1h: float,
    we_ratio: float | None,
    w_we: float,
    floor: float = 1.0,
) -> float:
    we_term = (0.0 if we_ratio is None else we_ratio) * w_we
    multiplier = 1.0 + vol_1h * w_1h + vol_1m * w_1m + we_term
    if not _finite(multiplier):
        return floor
    return max(floor, multiplier)


def min_entry_qty(price: float, ex: ExchangeSpec) -> float:
    raw = max(ex.min_qty, cost_to_qty(ex.min_cost, price, ex.c_mult))
    if raw == 0 or ex.qty_step <= 0:
        return 0.0
    steps = raw / ex.qty_step
    nearest = round(steps)
    if nearest > 0 and abs(steps - nearest) <= 1e-8:
        return max(nearest * ex.qty_step, raw)
    return math.ceil(steps - 1e-12) * ex.qty_step


class TrailingMartingaleCore:
    def __init__(self, params: TrailingMartingaleParams) -> None:
        self.params = params
        self.position_size = 0.0
        self.position_price = 0.0
        self.last_increase_fill_ms: int | None = None
        self.last_bar_ms: int | None = None
        self.trailing = TrailingBundle()
        self._emas = {
            self._ema_span(0): AdjustedEma(),
            self._ema_span(1): AdjustedEma(),
            self._mid_span(): AdjustedEma(),
        }
        self._vol_1m = AdjustedEma()
        self._vol_1h = AdjustedEma()
        self._hour_id: int | None = None
        self._hour_high = 0.0
        self._hour_low = math.inf
        self._closes: list[float] = []
        self.entry_block = "no_bars"

    def _ema_span(self, index: int) -> float:
        entry = self.params.side.entry
        return entry.ema_span_0 if index == 0 else entry.ema_span_1

    def _mid_span(self) -> float:
        return math.sqrt(self._ema_span(0) * self._ema_span(1))

    def _slot_limit(self) -> float:
        risk = self.params.side.risk
        if risk.n_positions <= 0 or risk.total_wallet_exposure_limit <= 0:
            return 0.0
        base = risk.total_wallet_exposure_limit / risk.n_positions
        raw = max(0.0, risk.we_excess_allowance_pct)
        if raw == 0 or base <= 0:
            return base
        max_effective = max(0.0, risk.total_wallet_exposure_limit / base - 1.0)
        return base * (1.0 + min(raw, max_effective))

    def _entry_cap(self) -> float:
        risk = self.params.side.risk
        cap = max(0.0, risk.total_wallet_exposure_limit)
        if risk.entry_gate_enabled and _finite(risk.entry_gate_threshold) and risk.entry_gate_threshold > 0:
            cap = min(cap, cap * risk.entry_gate_threshold)
        return cap

    def ema_bands(self) -> tuple[float, float] | None:
        values = [ema.value for ema in self._emas.values()]
        if any(not _finite(v) or v <= 0 for v in values):
            return None
        return min(values), max(values)

    def volatility(self) -> tuple[float, float]:
        vol_1m = self._vol_1m.value
        vol_1h = self._vol_1h.value
        return (
            vol_1m if _finite(vol_1m) and vol_1m > 0 else 0.0,
            vol_1h if _finite(vol_1h) and vol_1h > 0 else 0.0,
        )

    def ingest_bar(self, ts: datetime, high: float, low: float, close: float) -> None:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ts_ms = int(ts.timestamp() * 1000)
        if self.last_bar_ms is not None and ts_ms <= self.last_bar_ms:
            return
        if not (_finite(high) and _finite(low) and _finite(close) and close > 0 and high > 0 and low > 0):
            return
        self.last_bar_ms = ts_ms
        for span, ema in self._emas.items():
            ema.update(close, span)
        log_range = math.log(high / low) if high > 0 and low > 0 else 0.0
        span_1m = self.params.side.volatility_ema_span_1m
        if span_1m > 0:
            self._vol_1m.update(log_range, span_1m)
        self._roll_hour(ts, high, low)
        self._closes.append(close)
        keep = warmup_returns(self.params.side.cooldown.unilateralness_span) + 2
        if keep > 2 and len(self._closes) > keep:
            self._closes = self._closes[-keep:]
        if self.position_size > 0:
            self.trailing.update(high, low, close)

    def _roll_hour(self, ts: datetime, high: float, low: float) -> None:
        hour_id = int(ts.timestamp() // 3600)
        span = self.params.side.volatility_ema_span_1h
        if self._hour_id is None:
            self._hour_id = hour_id
            self._hour_high = high
            self._hour_low = low
            return
        if hour_id != self._hour_id:
            if (
                span > 0
                and self._hour_high > 0
                and self._hour_low > 0
                and _finite(self._hour_high)
                and _finite(self._hour_low)
            ):
                self._vol_1h.update(math.log(self._hour_high / self._hour_low), span)
            self._hour_id = hour_id
            self._hour_high = high
            self._hour_low = low
            return
        self._hour_high = max(self._hour_high, high)
        self._hour_low = min(self._hour_low, low)

    def apply_fill(self, qty_signed: float, price: float, ts_ms: int) -> None:
        old = self.position_size
        new_size, new_price = new_position(
            self.position_size,
            self.position_price,
            qty_signed,
            price,
            self.params.exchange.qty_step,
        )
        if abs(new_size) > abs(old) + self.params.exchange.qty_step * 0.5:
            self.last_increase_fill_ms = ts_ms
        if old == 0 and new_size != 0:
            self.trailing.reset()
        if new_size == 0:
            self.trailing.reset()
        self.position_size = new_size
        self.position_price = new_price if new_size else 0.0

    def note_exchange_position(self, size: float, price: float) -> None:
        step = self.params.exchange.qty_step
        if abs(size - self.position_size) <= step * 0.5:
            if size > 0 and price > 0:
                self.position_price = price
            return
        was = self.position_size
        self.position_size = size
        self.position_price = price if size else 0.0
        if size == 0 or (was == 0 and size != 0):
            self.trailing.reset()

    def sizing_balance(self, account_balance: float | None) -> float:
        override = self.params.balance_override
        if override is not None and _finite(override) and override > 0:
            return float(override)
        if account_balance is not None and _finite(account_balance) and account_balance > 0:
            return float(account_balance)
        return 0.0

    def cooldown_minutes(self, balance: float) -> float | None:
        spec = self.params.side.cooldown
        if spec.adverse_weight > 0:
            signed = signed_unilateralness(self._closes, spec.unilateralness_span)
            if signed is None:
                return None
            adverse = max(0.0, -signed)
        else:
            adverse = 0.0
        if spec.max_minutes is not None and max(spec.base_minutes, spec.min_minutes) >= spec.max_minutes:
            return spec.max_minutes
        minutes = spec.base_minutes
        limit = self._slot_limit()
        if spec.exposure_weight > 0:
            if self.position_size != 0 and limit <= 0:
                return spec.max_minutes
            ratio = 0.0 if self.position_size == 0 or limit <= 0 else (
                wallet_exposure(balance, self.position_size, self.position_price) / limit
            )
            minutes += spec.exposure_weight * max(0.0, ratio)
        if spec.adverse_weight > 0:
            minutes += spec.adverse_weight * adverse
        minutes = max(minutes, spec.min_minutes)
        if spec.max_minutes is not None:
            minutes = min(minutes, spec.max_minutes)
        return minutes

    def _cooldown_blocks(self, now_ms: int, balance: float) -> bool:
        minutes = self.cooldown_minutes(balance)
        if minutes is None:
            self.entry_block = "unilateralness_warmup"
            return True
        if not _finite(minutes) or minutes <= 0 or self.last_increase_fill_ms is None:
            self.entry_block = ""
            return False
        delay = int(math.ceil(minutes * 60_000.0))
        if now_ms < self.last_increase_fill_ms + delay:
            self.entry_block = "cooldown"
            return True
        self.entry_block = ""
        return False

    def compute_orders(
        self,
        bid: float,
        ask: float,
        now_ms: int,
        account_balance: float | None = None,
    ) -> list[OrderIntent]:
        if not (_finite(bid) and _finite(ask) and bid > 0 and ask > 0):
            return []
        balance = self.sizing_balance(account_balance)
        orders: list[OrderIntent] = []
        if self.position_size > 0:
            close = self._close_long(bid, ask, balance)
            if close is not None:
                orders.append(close)
        if self._slot_limit() <= 0 or balance <= 0:
            self.entry_block = "no_budget"
        elif self.ema_bands() is None:
            self.entry_block = "ema_warmup"
        elif self._cooldown_blocks(now_ms, balance):
            pass
        elif self._entry_gate_blocks(balance):
            self.entry_block = "exposure_gate"
        else:
            entry = self._entry_long(bid, ask, balance)
            if entry is not None:
                self.entry_block = ""
                orders.append(entry)
            elif not self.entry_block:
                self.entry_block = "no_entry"
        return orders

    def _entry_gate_blocks(self, balance: float) -> bool:
        if not self.params.side.risk.entry_gate_enabled:
            return False
        cap = self._entry_cap()
        if cap <= 0:
            return True
        we = wallet_exposure(balance, self.position_size, self.position_price)
        return we >= cap * 0.999

    def _entry_long(self, bid: float, ask: float, balance: float) -> OrderIntent | None:
        ex = self.params.exchange
        entry = self.params.side.entry
        bands = self.ema_bands()
        if bands is None:
            return None
        lower, _upper = bands
        initial_price = bid
        if entry.gates_initial():
            gated = round_step(lower * (1.0 - entry.initial_ema_dist), ex.price_step, "floor")
            initial_price = min(bid, gated)
        if initial_price <= ex.price_step:
            return None
        initial_qty = max(
            min_entry_qty(initial_price, ex),
            round_step(
                cost_to_qty(balance * self._slot_limit() * entry.initial_qty_pct, initial_price, ex.c_mult),
                ex.qty_step,
                "nearest",
            ),
        )
        if self.position_size <= 0:
            qty, price, tag = initial_qty, initial_price, "entry_initial"
        elif self.position_size < initial_qty * 0.8:
            qty = max(
                min_entry_qty(initial_price, ex),
                round_step(initial_qty - self.position_size, ex.qty_step, "floor"),
            )
            price, tag = initial_price, "entry_partial"
        else:
            if self.position_size < initial_qty:
                initial_qty = max(
                    round_step(self.position_size, ex.qty_step, "nearest"),
                    min_entry_qty(initial_price, ex),
                )
            reentry = self._reentry_long(bid, balance, initial_qty)
            if reentry is None:
                return None
            qty, price, tag = reentry
        return self._finalize_buy(qty, price, tag, bid, ask, balance)

    def _reentry_long(
        self,
        bid: float,
        balance: float,
        initial_qty: float,
    ) -> tuple[float, float, str] | None:
        ex = self.params.exchange
        entry = self.params.side.entry
        limit = self._slot_limit()
        we = wallet_exposure(balance, self.position_size, self.position_price, ex.c_mult)
        if we >= limit * 0.999:
            return None
        vol_1m, vol_1h = self.volatility()
        ratio = we / limit if limit > 0 else None
        if entry.retracement_base_pct > 0:
            return self._trailing_reentry(bid, balance, initial_qty, we, limit, vol_1m, vol_1h, ratio)
        spacing = dynamic_multiplier(
            vol_1m,
            vol_1h,
            entry.threshold_volatility_1m_weight,
            entry.threshold_volatility_1h_weight,
            ratio,
            entry.threshold_we_weight,
        )
        price = min(
            bid,
            round_price_distance(
                self.position_price,
                -entry.threshold_base_pct * spacing,
                ex.price_step,
                "floor",
            ),
        )
        if entry.gates_reentry():
            bands = self.ema_bands()
            if bands is None:
                return None
            gated = round_step(bands[0] * (1.0 - entry.initial_ema_dist), ex.price_step, "floor")
            price = min(price, min(bid, gated))
        if price <= ex.price_step:
            return None
        qty = self._reentry_qty(price, balance, limit, initial_qty)
        qty, tag = self._crop(qty, price, balance, we, limit)
        return qty, price, tag

    def _trailing_reentry(
        self,
        bid: float,
        balance: float,
        initial_qty: float,
        we: float,
        limit: float,
        vol_1m: float,
        vol_1h: float,
        ratio: float | None,
    ) -> tuple[float, float, str] | None:
        ex = self.params.exchange
        entry = self.params.side.entry
        threshold = max(0.0, entry.threshold_base_pct) * dynamic_multiplier(
            vol_1m,
            vol_1h,
            entry.threshold_volatility_1m_weight,
            entry.threshold_volatility_1h_weight,
            ratio,
            entry.threshold_we_weight,
        )
        retrace = max(0.0, entry.retracement_base_pct) * dynamic_multiplier(
            vol_1m,
            vol_1h,
            entry.retracement_volatility_1m_weight,
            entry.retracement_volatility_1h_weight,
            ratio,
            entry.retracement_we_weight,
        )
        bundle = self.trailing
        price = 0.0
        triggered = False
        if threshold <= 0:
            if retrace > 0 and bundle.max_since_min > bundle.min_since_open * (1.0 + retrace):
                triggered = True
                price = bid
        elif retrace <= 0:
            triggered = True
            price = min(
                bid,
                round_price_distance(self.position_price, -threshold, ex.price_step, "floor"),
            )
        elif (
            bundle.min_since_open < self.position_price * (1.0 - threshold)
            and bundle.max_since_min > bundle.min_since_open * (1.0 + retrace)
        ):
            triggered = True
            price = min(
                bid,
                round_price_distance(
                    self.position_price,
                    -threshold + retrace,
                    ex.price_step,
                    "floor",
                ),
            )
        if not triggered or price <= ex.price_step:
            return None
        qty = self._reentry_qty(price, balance, limit, initial_qty)
        qty, tag = self._crop(qty, price, balance, we, limit)
        if tag == "entry_grid":
            tag = "entry_trailing"
        elif tag == "entry_grid_cropped":
            tag = "entry_trailing_cropped"
        return qty, price, tag

    def _reentry_qty(self, price: float, balance: float, limit: float, initial_qty: float) -> float:
        ex = self.params.exchange
        entry = self.params.side.entry
        doubled = round_step(abs(self.position_size) * entry.double_down_factor, ex.qty_step, "nearest")
        floor_qty = cost_to_qty(balance * limit * entry.initial_qty_pct, price, ex.c_mult)
        qty = max(min_entry_qty(price, ex), round_step(max(doubled, floor_qty), ex.qty_step, "nearest"))
        return max(qty, initial_qty)

    def _crop(self, qty: float, price: float, balance: float, we: float, limit: float) -> tuple[float, str]:
        ex = self.params.exchange
        size = round_step(abs(self.position_size), ex.qty_step, "nearest")
        add = round_step(abs(qty), ex.qty_step, "nearest")
        new_size, new_price = new_position(size, self.position_price, add, price, ex.qty_step)
        filled_we = wallet_exposure(balance, new_size, new_price, ex.c_mult)
        tag = "entry_grid"
        if filled_we > limit * 1.01 and filled_we > we:
            cropped = interpolate(limit, [we, filled_we], [size, size + add]) - size
            qty = max(round_step(cropped, ex.qty_step, "nearest"), min_entry_qty(price, ex))
            tag = "entry_grid_cropped"
        else:
            qty = max(add, min_entry_qty(price, ex))
        return qty, tag

    def _finalize_buy(
        self,
        qty: float,
        price: float,
        tag: str,
        bid: float,
        ask: float,
        balance: float,
    ) -> OrderIntent | None:
        ex = self.params.exchange
        price = round_step(price, ex.price_step, "floor")
        if price <= ex.price_step or qty <= 0:
            return None
        we = wallet_exposure(balance, self.position_size, self.position_price, ex.c_mult)
        qty, cropped = self._crop(qty, price, balance, we, self._slot_limit())
        if cropped.endswith("cropped") and not tag.endswith("cropped"):
            tag = f"{tag}_cropped"
        qty = round_step(qty, ex.qty_step, "nearest")
        if qty <= 0:
            return None
        market = _use_market(
            qty,
            price,
            bid,
            ask,
            self.params.market_orders_allowed,
            self.params.market_order_near_touch_threshold,
        )
        return OrderIntent("BUY", qty, price, market, tag, False)

    def _close_long(self, bid: float, ask: float, balance: float) -> OrderIntent | None:
        if self.position_size <= 0 or balance <= 0 or self.position_price <= 0:
            return None
        ex = self.params.exchange
        close = self.params.side.close
        limit = self._slot_limit()
        we_ratio = wallet_exposure(balance, self.position_size, self.position_price, ex.c_mult) / limit if limit > 0 else 0.0
        vol_1m, vol_1h = self.volatility()
        threshold = (
            close.threshold_base_pct
            + we_ratio * close.threshold_we_weight
            + vol_1m * close.threshold_volatility_1m_weight
            + vol_1h * close.threshold_volatility_1h_weight
        )
        if close.retracement_base_pct > 0:
            order = self._trailing_close(ask, balance, threshold, vol_1m, vol_1h)
        else:
            order = self._grid_close(ask, balance, threshold)
        if order is None:
            return None
        qty, price, tag = order
        price = round_step(price, ex.price_step, "nearest")
        qty = round_step(qty, ex.qty_step, "nearest")
        if qty <= 0 or price <= ex.price_step:
            return None
        market = _use_market(
            -qty,
            price,
            bid,
            ask,
            self.params.market_orders_allowed,
            self.params.market_order_near_touch_threshold,
        )
        return OrderIntent("SELL", qty, price, market, tag, True)

    def _close_qty(self, price: float, balance: float, qty_pct: float) -> float:
        ex = self.params.exchange
        full = cost_to_qty(balance * self._slot_limit(), self.position_price, ex.c_mult)
        size = abs(self.position_size)
        leftover = max(0.0, size - full)
        minimum = min_entry_qty(price, ex)
        qty = min(
            round_step(size, ex.qty_step, "nearest"),
            max(minimum, round_step(full * qty_pct + leftover, ex.qty_step, "ceil")),
        )
        if 0 < qty < size and size - qty < minimum:
            return size
        return qty

    def _grid_close(self, ask: float, balance: float, threshold: float) -> tuple[float, float, str] | None:
        ex = self.params.exchange
        price = max(
            ask,
            round_price_distance(self.position_price, threshold, ex.price_step, "ceil"),
        )
        qty_pct = 1.0 if self.params.side.close.threshold_we_weight == 0 else self.params.side.close.qty_pct
        qty = self._close_qty(price, balance, qty_pct)
        if qty <= 0:
            return None
        return qty, price, "close_grid"

    def _trailing_close(
        self,
        ask: float,
        balance: float,
        threshold: float,
        vol_1m: float,
        vol_1h: float,
    ) -> tuple[float, float, str] | None:
        ex = self.params.exchange
        close = self.params.side.close
        retrace = max(0.0, close.retracement_base_pct) * dynamic_multiplier(
            vol_1m,
            vol_1h,
            close.retracement_volatility_1m_weight,
            close.retracement_volatility_1h_weight,
            None,
            0.0,
        )
        bundle = self.trailing
        if threshold <= 0:
            if not (retrace > 0 and bundle.min_since_max < bundle.max_since_open * (1.0 - retrace)):
                return None
            price = ask
        elif retrace <= 0:
            price = max(ask, round_price_distance(self.position_price, threshold, ex.price_step, "ceil"))
        elif (
            bundle.max_since_open > self.position_price * (1.0 + threshold)
            and bundle.min_since_max < bundle.max_since_open * (1.0 - retrace)
        ):
            price = max(
                ask,
                round_price_distance(
                    self.position_price,
                    threshold - retrace,
                    ex.price_step,
                    "ceil",
                ),
            )
        else:
            return None
        qty = self._close_qty(price, balance, close.qty_pct)
        if qty <= 0:
            return None
        return qty, price, "close_trailing"

    def snapshot(self) -> dict[str, float | str | int | None]:
        bands = self.ema_bands()
        vol_1m, vol_1h = self.volatility()
        return {
            "position_size": self.position_size,
            "position_price": self.position_price,
            "entry_block": self.entry_block,
            "ema_lower": None if bands is None else bands[0],
            "ema_upper": None if bands is None else bands[1],
            "volatility_1m": vol_1m,
            "volatility_1h": vol_1h,
            "last_bar_ms": self.last_bar_ms,
            "closes": len(self._closes),
        }

    def to_state_dict(self) -> dict:
        return {
            "position_size": self.position_size,
            "position_price": self.position_price,
            "last_increase_fill_ms": self.last_increase_fill_ms,
            "last_bar_ms": self.last_bar_ms,
            "trailing": self.trailing.state(),
            "emas": {str(span): ema.state() for span, ema in self._emas.items()},
            "vol_1m": self._vol_1m.state(),
            "vol_1h": self._vol_1h.state(),
            "hour_id": self._hour_id,
            "hour_high": self._hour_high,
            "hour_low": self._hour_low if _finite(self._hour_low) else None,
            "closes": self._closes,
        }

    def load_state_dict(self, raw: dict) -> None:
        self.position_size = float(raw.get("position_size") or 0.0)
        self.position_price = float(raw.get("position_price") or 0.0)
        last = raw.get("last_increase_fill_ms")
        self.last_increase_fill_ms = int(last) if last is not None else None
        bar = raw.get("last_bar_ms")
        self.last_bar_ms = int(bar) if bar is not None else None
        self.trailing.load(raw.get("trailing"))
        emas = raw.get("emas") or {}
        for span, ema in self._emas.items():
            ema.load(emas.get(str(span)) or emas.get(span))
        self._vol_1m.load(raw.get("vol_1m"))
        self._vol_1h.load(raw.get("vol_1h"))
        hour = raw.get("hour_id")
        self._hour_id = int(hour) if hour is not None else None
        self._hour_high = float(raw.get("hour_high") or 0.0)
        low = raw.get("hour_low")
        self._hour_low = math.inf if low is None else float(low)
        self._closes = [float(v) for v in raw.get("closes") or []]


def _use_market(qty_signed: float, price: float, bid: float, ask: float, allowed: bool, threshold: float) -> bool:
    if not allowed or price <= 0:
        return False
    if bid > 0 and ask > 0:
        mid = (bid + ask) * 0.5
    else:
        mid = max(bid, ask)
    if not _finite(mid) or mid <= 0:
        return False
    if qty_signed > 0 and price >= mid:
        return True
    if qty_signed < 0 and price <= mid:
        return True
    if qty_signed > 0:
        diff = abs(1.0 - price / mid)
    else:
        diff = abs(price / mid - 1.0)
    return diff <= max(0.0, threshold)
