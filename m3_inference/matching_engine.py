#!/usr/bin/env python3
"""Five-field-ingress matching engine with anonymous internal FIFO orders."""

from __future__ import annotations

import heapq
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable

try:
    from .price_cage import rounded_cage_boundary
except ImportError:  # standalone (non-package) execution
    from price_cage import rounded_cage_boundary


BID = "B"
ASK = "S"
ADD = "ADD"
CANCEL = "CANCEL"

S1_FIELDS = ["time", "action", "side", "price", "volume"]


@dataclass(frozen=True, slots=True)
class S1Action:
    time: str
    action: str
    side: str
    price: int | None
    volume: int


@dataclass(slots=True)
class S1InternalOrder:
    """Engine-owned order identity; never populated from a source order ID."""

    internal_order_id: int
    side: str
    price: int | None
    remaining_volume: int


@dataclass(frozen=True, slots=True)
class S1Fill:
    time: str
    phase: str
    price: int
    volume: int
    buy_internal_order_id: int
    sell_internal_order_id: int
    aggressor_side: str


@dataclass(frozen=True, slots=True)
class S1Cancellation:
    time: str
    side: str
    price: int
    volume: int
    internal_order_id: int
    parked: bool


FillSink = Callable[[S1Fill], None]
CancelSink = Callable[[S1Cancellation], None]


class S1PriceLevelEngine:
    """Match ordered five-field actions using engine-owned price-time queues.

    Source order IDs are not accepted. Every ADD receives a deterministic,
    per-engine integer identity. Aggregate counters are maintained alongside
    the FIFO queues so full-depth market-by-price snapshots remain inexpensive.
    """

    def __init__(
        self,
        market: str,
        trade_date: str = "",
        security_id: str = "",
        *,
        fill_sink: FillSink | None = None,
        cancel_sink: CancelSink | None = None,
    ) -> None:
        if market not in ("SH", "SZ"):
            raise ValueError(f"unsupported market: {market}")
        self.market = market
        self.trade_date = trade_date
        self.security_id = security_id
        self.fill_sink = fill_sink
        self.cancel_sink = cancel_sink

        self.bids: Counter[int] = Counter()
        self.asks: Counter[int] = Counter()
        self.parked_bids: Counter[int] = Counter()
        self.parked_asks: Counter[int] = Counter()

        self.bid_queues: dict[int, deque[S1InternalOrder]] = {}
        self.ask_queues: dict[int, deque[S1InternalOrder]] = {}
        self.parked_bid_queues: dict[int, deque[S1InternalOrder]] = {}
        self.parked_ask_queues: dict[int, deque[S1InternalOrder]] = {}

        self.bid_heap: list[int] = []
        self.ask_heap: list[int] = []
        self.parked_bid_heap: list[int] = []
        self.parked_ask_heap: list[int] = []

        self.auction_market: Counter[str] = Counter()
        self.auction_market_queues: dict[str, deque[S1InternalOrder]] = {
            BID: deque(),
            ASK: deque(),
        }
        self.stats: Counter[str] = Counter()
        self.opening_cleared = False
        self.closing_cleared = False
        self.last_trade_price: int | None = None
        self._next_internal_order_id = 1

    @property
    def uses_historical_chinext_cage(self) -> bool:
        return (
            self.market == "SZ"
            and self.security_id.startswith("300")
            and "20200824" <= self.trade_date < "20230410"
        )

    def _levels(self, side: str) -> Counter[int]:
        if side == BID:
            return self.bids
        if side == ASK:
            return self.asks
        raise ValueError(f"invalid side: {side!r}")

    def _queues(self, side: str) -> dict[int, deque[S1InternalOrder]]:
        if side == BID:
            return self.bid_queues
        if side == ASK:
            return self.ask_queues
        raise ValueError(f"invalid side: {side!r}")

    def _parked_levels(self, side: str) -> Counter[int]:
        if side == BID:
            return self.parked_bids
        if side == ASK:
            return self.parked_asks
        raise ValueError(f"invalid side: {side!r}")

    def _parked_queues(self, side: str) -> dict[int, deque[S1InternalOrder]]:
        if side == BID:
            return self.parked_bid_queues
        if side == ASK:
            return self.parked_ask_queues
        raise ValueError(f"invalid side: {side!r}")

    def _active_heap(self, side: str) -> list[int]:
        if side == BID:
            return self.bid_heap
        if side == ASK:
            return self.ask_heap
        raise ValueError(f"invalid side: {side!r}")

    @staticmethod
    def _heap_value(side: str, price: int) -> int:
        return -price if side == BID else price

    @staticmethod
    def _price_from_heap(side: str, value: int) -> int:
        return -value if side == BID else value

    def _push_active_price(self, side: str, price: int) -> None:
        heapq.heappush(self._active_heap(side), self._heap_value(side, price))

    def best_price(self, side: str) -> int | None:
        levels = self._levels(side)
        queues = self._queues(side)
        heap = self._active_heap(side)
        while heap:
            price = self._price_from_heap(side, heap[0])
            queue = queues.get(price)
            while queue and queue[0].remaining_volume <= 0:
                queue.popleft()
            if levels.get(price, 0) > 0 and queue:
                return price
            heapq.heappop(heap)
            levels.pop(price, None)
            queues.pop(price, None)
        return None

    def level_qty(self, side: str, price: int) -> int:
        return max(0, self._levels(side).get(price, 0))

    def top_levels(self, side: str, depth: int = 0) -> list[tuple[int, int]]:
        levels = self._levels(side)
        rows = [(price, qty) for price, qty in levels.items() if qty > 0]
        rows.sort(reverse=side == BID)
        return rows if depth <= 0 else rows[:depth]

    def total_qty(self, side: str) -> int:
        return sum(qty for qty in self._levels(side).values() if qty > 0)

    @property
    def live_order_count(self) -> int:
        queue_groups = (
            self.bid_queues,
            self.ask_queues,
            self.parked_bid_queues,
            self.parked_ask_queues,
        )
        return sum(len(queue) for group in queue_groups for queue in group.values()) + sum(
            len(queue) for queue in self.auction_market_queues.values()
        )

    def order_level_snapshot(
        self, side: str, *, include_parked: bool = False
    ) -> list[tuple[int, int, int]]:
        """Return (internal_order_id, price, remaining_volume) in book priority."""

        rows: list[tuple[int, int, int]] = []
        queues = self._queues(side)
        prices = sorted(queues, reverse=side == BID)
        for price in prices:
            rows.extend(
                (order.internal_order_id, price, order.remaining_volume)
                for order in queues[price]
                if order.remaining_volume > 0
            )
        if include_parked:
            parked = self._parked_queues(side)
            parked_prices = sorted(parked, reverse=side == BID)
            for price in parked_prices:
                rows.extend(
                    (order.internal_order_id, price, order.remaining_volume)
                    for order in parked[price]
                    if order.remaining_volume > 0
                )
        return rows

    def _is_auction(self, time_text: str) -> bool:
        return time_text < "09:30:00.000" or time_text >= "14:57:00.000"

    def _is_continuous(self, time_text: str) -> bool:
        return (
            "09:30:00.000" <= time_text < "11:30:00.000"
            or "13:00:00.000" <= time_text < "14:57:00.000"
        )

    def advance_to(self, time_text: str) -> None:
        if not self.opening_cleared and time_text >= "09:30:00.000":
            self._clear_auction("OPEN", "09:30:00.000")
            self.opening_cleared = True
        if not self.closing_cleared and time_text >= "15:00:00.000":
            self._clear_auction("CLOSE", "15:00:00.000")
            self.closing_cleared = True

    def _new_internal_order(self, action: S1Action) -> S1InternalOrder:
        order = S1InternalOrder(
            internal_order_id=self._next_internal_order_id,
            side=action.side,
            price=action.price,
            remaining_volume=action.volume,
        )
        self._next_internal_order_id += 1
        self.stats["internal_orders_created"] += 1
        return order

    def process(self, action: S1Action) -> int | None:
        if action.volume <= 0:
            self.stats["nonpositive_volume"] += 1
            return None
        if action.side not in (BID, ASK):
            self.stats["invalid_side"] += 1
            return None
        self.advance_to(action.time)
        self.stats["input_actions"] += 1
        self.stats[f"action_{action.action}"] += 1

        internal_order_id: int | None = None
        if action.action == CANCEL:
            self._cancel(action)
        elif action.action == ADD:
            order = self._new_internal_order(action)
            internal_order_id = order.internal_order_id
            self._add(order, action.time)
        else:
            self.stats["invalid_action"] += 1
        if self._is_continuous(action.time):
            self._activate_parked(action.time)
        return internal_order_id

    def _cage_reference(self, side: str) -> int | None:
        if side == BID:
            return self.best_price(ASK) or self.best_price(BID) or self.last_trade_price
        return self.best_price(BID) or self.best_price(ASK) or self.last_trade_price

    def _cage_allows(self, side: str, price: int, time_text: str) -> bool:
        if not self.uses_historical_chinext_cage or not self._is_continuous(time_text):
            return True
        reference = self._cage_reference(side)
        if reference is None:
            return True
        if side == BID:
            return price <= rounded_cage_boundary(reference, 102)
        return price >= rounded_cage_boundary(reference, 98)

    def _append_limit_order(self, order: S1InternalOrder, *, parked: bool) -> None:
        if order.price is None or order.remaining_volume <= 0:
            raise ValueError("resting limit order requires price and positive volume")
        levels = self._parked_levels(order.side) if parked else self._levels(order.side)
        queues = self._parked_queues(order.side) if parked else self._queues(order.side)
        price = order.price
        is_new_level = levels.get(price, 0) <= 0
        queue = queues.setdefault(price, deque())
        queue.append(order)
        levels[price] += order.remaining_volume
        if is_new_level:
            if parked:
                heap = self.parked_bid_heap if order.side == BID else self.parked_ask_heap
                heapq.heappush(heap, price if order.side == BID else -price)
            else:
                self._push_active_price(order.side, price)
        self.stats["internal_orders_rested"] += 1

    def _consume_fifo(
        self,
        side: str,
        price: int,
        volume: int,
        *,
        parked: bool,
        piece_sink: Callable[[S1InternalOrder, int], None] | None = None,
    ) -> int:
        levels = self._parked_levels(side) if parked else self._levels(side)
        queues = self._parked_queues(side) if parked else self._queues(side)
        queue = queues.get(price)
        if not queue or volume <= 0:
            return 0
        remaining = volume
        consumed = 0
        while queue and remaining > 0:
            order = queue[0]
            if order.remaining_volume <= 0:
                queue.popleft()
                continue
            take = min(order.remaining_volume, remaining)
            order.remaining_volume -= take
            levels[price] -= take
            remaining -= take
            consumed += take
            if piece_sink is not None:
                piece_sink(order, take)
            if order.remaining_volume == 0:
                queue.popleft()
                self.stats["internal_resting_orders_depleted"] += 1
        if levels.get(price, 0) <= 0:
            levels.pop(price, None)
            queues.pop(price, None)
        elif not queue:
            raise AssertionError(f"positive aggregate without FIFO orders: {side} {price}")
        return consumed

    def _cancel(self, action: S1Action) -> None:
        if action.price is None:
            self.stats["cancel_without_price"] += 1
            self.stats["cancel_shortfall_qty"] += action.volume
            return
        remaining = action.volume
        parked_first = not self._cage_allows(action.side, action.price, action.time)
        sources = (True, False) if parked_first else (False, True)
        for parked in sources:
            def record(order: S1InternalOrder, qty: int, is_parked: bool = parked) -> None:
                self.stats["cancel_order_segments"] += 1
                if self.cancel_sink is not None:
                    self.cancel_sink(
                        S1Cancellation(
                            time=action.time,
                            side=action.side,
                            price=action.price,
                            volume=qty,
                            internal_order_id=order.internal_order_id,
                            parked=is_parked,
                        )
                    )

            removed = self._consume_fifo(
                action.side,
                action.price,
                remaining,
                parked=parked,
                piece_sink=record,
            )
            if removed:
                self.stats[
                    "parked_cancel_applied_qty" if parked else "cancel_applied_qty"
                ] += removed
                remaining -= removed
            if remaining == 0:
                break
        self.stats["cancel_shortfall_qty"] += remaining

    def _add(self, order: S1InternalOrder, time_text: str) -> None:
        if self._is_auction(time_text):
            if order.price is None:
                self.auction_market[order.side] += order.remaining_volume
                self.auction_market_queues[order.side].append(order)
                self.stats["auction_market_add_qty"] += order.remaining_volume
            else:
                self._append_limit_order(order, parked=False)
                self.stats["auction_limit_add_qty"] += order.remaining_volume
            return

        if not self._is_continuous(time_text):
            if order.price is None:
                self.stats["break_market_rejected_qty"] += order.remaining_volume
            else:
                self._append_limit_order(order, parked=False)
                self.stats["break_limit_queued_qty"] += order.remaining_volume
            return

        if order.price is not None and not self._cage_allows(
            order.side, order.price, time_text
        ):
            self._append_limit_order(order, parked=True)
            self.stats["price_cage_parked_qty"] += order.remaining_volume
            self.stats["price_cage_parked_actions"] += 1
            return

        self._match_or_rest(order, time_text)

    def _emit_fill(
        self,
        time_text: str,
        phase: str,
        price: int,
        volume: int,
        buy_order_id: int,
        sell_order_id: int,
        aggressor_side: str,
    ) -> None:
        if self.fill_sink is not None:
            self.fill_sink(
                S1Fill(
                    time=time_text,
                    phase=phase,
                    price=price,
                    volume=volume,
                    buy_internal_order_id=buy_order_id,
                    sell_internal_order_id=sell_order_id,
                    aggressor_side=aggressor_side,
                )
            )

    def _match_or_rest(self, active: S1InternalOrder, time_text: str) -> None:
        passive_side = ASK if active.side == BID else BID
        while active.remaining_volume > 0:
            best = self.best_price(passive_side)
            if best is None:
                break
            if active.price is not None:
                crosses = active.price >= best if active.side == BID else active.price <= best
                if not crosses:
                    break

            level_start = active.remaining_volume

            def fill_passive(passive: S1InternalOrder, qty: int) -> None:
                active.remaining_volume -= qty
                buy_id = (
                    active.internal_order_id
                    if active.side == BID
                    else passive.internal_order_id
                )
                sell_id = (
                    active.internal_order_id
                    if active.side == ASK
                    else passive.internal_order_id
                )
                self.stats["continuous_fill_count"] += 1
                self._emit_fill(
                    time_text,
                    "CONTINUOUS",
                    best,
                    qty,
                    buy_id,
                    sell_id,
                    active.side,
                )

            traded = self._consume_fifo(
                passive_side,
                best,
                active.remaining_volume,
                parked=False,
                piece_sink=fill_passive,
            )
            if traded <= 0:
                raise AssertionError(f"best level has no consumable orders: {passive_side} {best}")
            if active.remaining_volume != level_start - traded:
                raise AssertionError("active and passive fill quantities diverged")
            self.last_trade_price = best
            self.stats["continuous_fill_segments"] += 1
            self.stats["continuous_fill_qty"] += traded

        if active.remaining_volume > 0 and active.price is not None:
            remaining = active.remaining_volume
            self._append_limit_order(active, parked=False)
            self.stats["rested_qty"] += remaining
        elif active.remaining_volume > 0:
            self.stats["market_residual_canceled_qty"] += active.remaining_volume

    def _activate_parked(self, time_text: str) -> None:
        if not self.uses_historical_chinext_cage:
            return
        while True:
            activated = False
            for side in (BID, ASK):
                parked = self._parked_levels(side)
                parked_queues = self._parked_queues(side)
                heap = self.parked_bid_heap if side == BID else self.parked_ask_heap
                while heap:
                    price = heap[0] if side == BID else -heap[0]
                    if parked.get(price, 0) > 0 and parked_queues.get(price):
                        break
                    heapq.heappop(heap)
                if not heap:
                    continue
                price = heap[0] if side == BID else -heap[0]
                if not self._cage_allows(side, price, time_text):
                    continue
                heapq.heappop(heap)
                queue = parked_queues.pop(price)
                qty = parked.pop(price)
                self.stats["price_cage_activated_qty"] += qty
                self.stats["price_cage_activated_levels"] += 1
                while queue:
                    order = queue.popleft()
                    if order.remaining_volume > 0:
                        self._match_or_rest(order, time_text)
                activated = True
                break
            if not activated:
                return

    def _auction_volume_at(self, price: int) -> tuple[int, int, int]:
        buy_qty = self.auction_market[BID] + sum(
            qty for level, qty in self.bids.items() if level >= price and qty > 0
        )
        sell_qty = self.auction_market[ASK] + sum(
            qty for level, qty in self.asks.items() if level <= price and qty > 0
        )
        return min(buy_qty, sell_qty), buy_qty, sell_qty

    def _auction_price_and_volume(self) -> tuple[int | None, int]:
        candidates = sorted(
            {price for price, qty in self.bids.items() if qty > 0}
            | {price for price, qty in self.asks.items() if qty > 0}
        )
        if not candidates:
            return None, 0
        scored = []
        for price in candidates:
            matched, buy_qty, sell_qty = self._auction_volume_at(price)
            scored.append((price, matched, abs(buy_qty - sell_qty)))
        max_volume = max(row[1] for row in scored)
        if max_volume <= 0:
            return None, 0
        best = [row for row in scored if row[1] == max_volume]
        min_imbalance = min(row[2] for row in best)
        best_prices = [row[0] for row in best if row[2] == min_imbalance]
        if len(best_prices) > 1:
            self.stats["auction_price_tie"] += 1
        return (min(best_prices) + max(best_prices)) // 2, max_volume

    def _auction_head(self, side: str, clearing_price: int) -> tuple[S1InternalOrder, bool] | None:
        market_queue = self.auction_market_queues[side]
        while market_queue and market_queue[0].remaining_volume <= 0:
            market_queue.popleft()
        if market_queue:
            return market_queue[0], True
        price = self.best_price(side)
        if price is None:
            return None
        eligible = price >= clearing_price if side == BID else price <= clearing_price
        if not eligible:
            return None
        return self._queues(side)[price][0], False

    def _decrease_auction_order(
        self,
        order: S1InternalOrder,
        volume: int,
        *,
        market: bool,
    ) -> None:
        if market:
            queue = self.auction_market_queues[order.side]
            if not queue or queue[0] is not order:
                raise AssertionError("auction market FIFO head changed")
            order.remaining_volume -= volume
            self.auction_market[order.side] -= volume
            if order.remaining_volume == 0:
                queue.popleft()
                self.stats["internal_resting_orders_depleted"] += 1
            return
        if order.price is None:
            raise AssertionError("limit auction order has no price")
        consumed = self._consume_fifo(
            order.side,
            order.price,
            volume,
            parked=False,
        )
        if consumed != volume:
            raise AssertionError("auction limit queue underflow")

    def _discard_auction_market_residuals(self) -> None:
        for side in (BID, ASK):
            queue = self.auction_market_queues[side]
            residual = sum(order.remaining_volume for order in queue)
            if residual:
                self.stats["auction_market_residual_canceled_qty"] += residual
            queue.clear()
        self.auction_market.clear()

    def _clear_auction(self, name: str, time_text: str) -> None:
        price, expected_volume = self._auction_price_and_volume()
        remaining = expected_volume
        if price is not None:
            while remaining > 0:
                buy_head = self._auction_head(BID, price)
                sell_head = self._auction_head(ASK, price)
                if buy_head is None or sell_head is None:
                    break
                buy_order, buy_market = buy_head
                sell_order, sell_market = sell_head
                traded = min(
                    remaining,
                    buy_order.remaining_volume,
                    sell_order.remaining_volume,
                )
                if traded <= 0:
                    raise AssertionError("nonpositive auction fill")
                self._decrease_auction_order(buy_order, traded, market=buy_market)
                self._decrease_auction_order(sell_order, traded, market=sell_market)
                remaining -= traded
                self.stats["auction_fill_count"] += 1
                self._emit_fill(
                    time_text,
                    name,
                    price,
                    traded,
                    buy_order.internal_order_id,
                    sell_order.internal_order_id,
                    "",
                )
            if expected_volume > remaining:
                self.last_trade_price = price
        if remaining:
            self.stats["auction_consume_shortfall_qty"] += remaining
        actual_volume = expected_volume - remaining
        self.stats[f"{name.lower()}_auction_volume"] += actual_volume
        self.stats[f"{name.lower()}_auction_count"] += 1
        self._discard_auction_market_residuals()

    def check_invariants(self) -> None:
        seen_ids: set[int] = set()
        groups = (
            (BID, False, self.bids, self.bid_queues),
            (ASK, False, self.asks, self.ask_queues),
            (BID, True, self.parked_bids, self.parked_bid_queues),
            (ASK, True, self.parked_asks, self.parked_ask_queues),
        )
        for side, _parked, levels, queues in groups:
            if set(levels) != set(queues):
                raise AssertionError(f"level/queue keys differ for {side}: {levels.keys()} {queues.keys()}")
            for price, queue in queues.items():
                total = 0
                for order in queue:
                    if order.internal_order_id in seen_ids:
                        raise AssertionError(f"duplicate live internal order ID: {order.internal_order_id}")
                    seen_ids.add(order.internal_order_id)
                    if order.side != side or order.price != price or order.remaining_volume <= 0:
                        raise AssertionError(f"invalid internal order: {order}")
                    total += order.remaining_volume
                if total != levels[price] or total <= 0:
                    raise AssertionError(
                        f"aggregate/FIFO mismatch: {side} {price} total={total} level={levels[price]}"
                    )
        for side, queue in self.auction_market_queues.items():
            total = 0
            for order in queue:
                if order.internal_order_id in seen_ids:
                    raise AssertionError(f"duplicate live internal order ID: {order.internal_order_id}")
                seen_ids.add(order.internal_order_id)
                if order.side != side or order.price is not None or order.remaining_volume <= 0:
                    raise AssertionError(f"invalid auction market order: {order}")
                total += order.remaining_volume
            if total != self.auction_market.get(side, 0):
                raise AssertionError(
                    f"auction market mismatch: {side} total={total} counter={self.auction_market.get(side, 0)}"
                )
        if len(seen_ids) != self.live_order_count:
            raise AssertionError("live order count mismatch")

    def finalize(self) -> None:
        self.advance_to("15:00:00.000")
