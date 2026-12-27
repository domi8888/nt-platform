"""Reusable multi-order reconciler with two-phase cancel-replace and post-only backoff.

Zero NautilusTrader dependency so both live strategies and fast offline replay
share the exact same order diff semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

OrderSideStr = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class DesiredOrder:
    side: OrderSideStr
    price: Decimal
    qty: Decimal
    tag: str = ""
    lot_id: str | None = None


@dataclass(frozen=True)
class ActiveOrderView:
    client_order_id: str
    side: OrderSideStr
    price: Decimal
    qty: Decimal
    leaves_qty: Decimal
    tag: str = ""
    lot_id: str | None = None


@dataclass(frozen=True)
class OrderSyncPlan:
    to_cancel: list[str] = field(default_factory=list)
    to_submit: list[DesiredOrder] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


class OrderSyncEngine:
    """Reconciles desired vs. active resting orders per side.

    Guarantees:
    - Exact (side, price, qty) matches are kept untouched to preserve queue priority.
    - Two-phase safety per side: never submits new orders on a side while any cancel
      or submit is still in flight on that side (critical on Binance Spot CashAccount
      where balances remain locked until cancel confirmation and modify_order is unsupported).
    - Per-side exponential backoff after post-only rejections.
    """

    def __init__(
        self,
        initial_backoff_ms: int = 500,
        max_backoff_ms: int = 5000,
    ) -> None:
        self.initial_backoff_ns = max(0, int(initial_backoff_ms)) * 1_000_000
        self.max_backoff_ns = max(self.initial_backoff_ns, int(max_backoff_ms) * 1_000_000)
        self.next_allowed_ns: dict[OrderSideStr, int] = {"SELL": 0, "BUY": 0}
        self.reject_streak: dict[OrderSideStr, int] = {"SELL": 0, "BUY": 0}

    def record_post_only_reject(self, side: OrderSideStr, now_ns: int) -> int:
        """Apply exponential backoff for the rejected side and return delay in ns."""
        streak = self.reject_streak[side]
        if self.initial_backoff_ns <= 0:
            delay_ns = 0
        else:
            delay_ns = min(self.max_backoff_ns, self.initial_backoff_ns * (2**streak))
        self.reject_streak[side] = streak + 1
        self.next_allowed_ns[side] = max(self.next_allowed_ns[side], now_ns + delay_ns)
        return delay_ns

    def record_order_ok(self, side: OrderSideStr) -> None:
        self.reject_streak[side] = 0
        self.next_allowed_ns[side] = 0

    def plan(
        self,
        desired: list[DesiredOrder],
        active: list[ActiveOrderView],
        pending_cancel: set[str],
        pending_submit: dict[str, OrderSideStr],
        now_ns: int,
    ) -> OrderSyncPlan:
        to_cancel: list[str] = []
        to_submit: list[DesiredOrder] = []
        kept: list[str] = []

        for side in ("SELL", "BUY"):
            side_desired = [d for d in desired if d.side == side]
            side_active = [a for a in active if a.side == side]

            has_pending_cancel = any(a.client_order_id in pending_cancel for a in side_active)
            # Also handle cancel IDs tracked even if temporarily absent from active snapshot
            # by leaving caller responsible for pruning closed IDs; here we check active match.
            cancelable_active = [a for a in side_active if a.client_order_id not in pending_cancel]
            has_pending_submit = any(s == side for s in pending_submit.values())

            # Greedy 1-to-1 match by exact (price, qty), or keep partially filled order at matching price.
            remaining_active = list(cancelable_active)
            unmatched_desired: list[DesiredOrder] = []
            for d in side_desired:
                match_idx: int | None = None
                for idx, a in enumerate(remaining_active):
                    if a.price == d.price and (a.qty == d.qty or a.leaves_qty < a.qty):
                        match_idx = idx
                        break
                if match_idx is not None:
                    matched = remaining_active.pop(match_idx)
                    kept.append(matched.client_order_id)
                else:
                    unmatched_desired.append(d)

            side_cancels = [a.client_order_id for a in remaining_active]
            to_cancel.extend(side_cancels)

            # Two-phase: do not submit on this side if any cancel/submit is in flight or cooling down.
            if (
                unmatched_desired
                and not has_pending_cancel
                and not side_cancels
                and not has_pending_submit
                and now_ns >= self.next_allowed_ns[side]
            ):
                to_submit.extend(unmatched_desired)

        return OrderSyncPlan(to_cancel=to_cancel, to_submit=to_submit, kept=kept)
