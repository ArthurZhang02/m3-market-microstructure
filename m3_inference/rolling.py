"""Generate k, consume the oldest k of 1024, retain exactly 1024-k."""
from __future__ import annotations

from dataclasses import dataclass
from .schema import Order, WINDOW, validate_k


@dataclass
class RoundResult:
    index: int
    generated: list[Order]
    matched: list[Order]
    pending: list[Order]
    start_seconds: float
    generation_start_seconds: float
    end_seconds: float
    stop_reason: str | None


class RollingInference:
    def __init__(self, model, book, pending: list[Order], *, k: int):
        self.k = validate_k(k)
        self.context_length = WINDOW - self.k
        if len(pending) != self.context_length:
            raise ValueError(f"Expected {self.context_length} pending orders for k={self.k}")
        self.model, self.book = model, book
        self.pending = list(pending)
        self.round_index = 0
        self.stopped = False

    def step(self) -> RoundResult:
        if self.stopped:
            raise RuntimeError("Rollout stopped at a continuous-session boundary")
        start = self.book.seconds
        generation_start = start + sum(x.delta_time_seconds for x in self.pending)
        generated = list(self.model.predict(self.book.lob(),
                         self.book.conditioning_state(self.pending[0].delta_time_seconds),
                         list(self.pending), open_mid=self.book.open_mid, k=self.k))
        if len(generated) != self.k:
            raise ValueError(f"Model returned {len(generated)} orders, expected {self.k}")
        window = self.pending + generated
        assert len(window) == WINDOW
        matched = []
        for order in window[:self.k]:
            if not self.book.apply(order):
                self.stopped = True
                break
            matched.append(order)
        self.pending = window[len(matched):]
        if not self.stopped and len(self.pending) != self.context_length:
            raise RuntimeError("Rolling context length changed unexpectedly")
        self.round_index += 1
        return RoundResult(self.round_index, generated, matched, list(self.pending), start,
                           generation_start, self.book.seconds,
                           "session_boundary" if self.stopped else None)
