"""Persistent matching state; only the model's view is cut to 100 levels."""
from __future__ import annotations

import math
import numpy as np

from .matching_engine import S1Action, S1PriceLevelEngine
from .schema import Order, PRICE_SCALE, continuous_session, price_int, time_text


class BookState:
    def __init__(self, engine, *, open_mid, seconds, reference_mid, session):
        self.engine = engine
        self.open_mid = float(open_mid)
        self.seconds = float(seconds)
        self.reference_mid = float(reference_mid)
        self.session = session
        self.fills = []
        self.engine.fill_sink = self.fills.append
        if not all(math.isfinite(x) for x in (self.open_mid, self.seconds, self.reference_mid)):
            raise ValueError("Nonfinite book metadata")
        if self.open_mid <= 0 or self.reference_mid <= 0:
            raise ValueError("Opening and reference midpoint must be positive")

    @classmethod
    def from_pack(cls, pack: dict, pending: list[Order]) -> "BookState":
        lob = np.asarray(pack["lob"], dtype=np.float64)
        if lob.shape != (2, 100, 2) or not np.isfinite(lob).all():
            raise ValueError("lob must be finite [2,100,2], ask then bid, CNY price then shares")
        if not pending:
            raise ValueError("Pending context cannot be empty")
        session = continuous_session(float(pack["clock_seconds"]) + pending[0].delta_time_seconds)
        engine = S1PriceLevelEngine(str(pack["market"]), str(pack["date"]), str(pack["security_id"]))
        engine.opening_cleared = True
        full = pack.get("full_lob", lob.tolist())
        if len(full) != 2:
            raise ValueError("full_lob must contain asks then bids")
        valid = [[], []]
        for axis, rows in enumerate(full):
            previous = None
            for price, volume in rows:
                if not math.isfinite(float(price)) or not math.isfinite(float(volume)):
                    raise ValueError("Nonfinite seed price or volume")
                if float(price) == 0 and float(volume) == 0:
                    continue
                p = int(round(float(price) * 100)) * 10000
                if not math.isclose(p / PRICE_SCALE, float(price), rel_tol=2e-7, abs_tol=1e-6):
                    raise ValueError("Seed price is not on the CNY 0.01 grid")
                quantity = int(volume)
                if p <= 0 or p % 10000 or quantity <= 0 or quantity != float(volume):
                    raise ValueError("Seed levels require a positive tick price and integer shares")
                if previous is not None and (p <= previous if axis == 0 else p >= previous):
                    raise ValueError("Seed levels must be unique and ordered best to worst")
                previous = p
                valid[axis].append((p, quantity))
        if valid[0] and valid[1] and valid[1][0][0] >= valid[0][0][0]:
            raise ValueError("Crossed seed LOB")
        for axis, side in enumerate(("S", "B")):
            for p, quantity in valid[axis]:
                engine.process(S1Action(time_text(session[0]), "ADD", side, p, quantity))
        engine.check_invariants()
        state = cls(engine, open_mid=pack["open_mid"], seconds=pack["clock_seconds"],
                    reference_mid=pack.get("reference_mid", pack["open_mid"]), session=session)
        if not np.allclose(state.lob().astype(np.float64), lob, rtol=2e-7, atol=1e-6):
            raise ValueError("lob must equal the first 100 levels of full_lob")
        state._refresh_mid()
        return state

    def _refresh_mid(self):
        bid, ask = self.engine.best_price("B"), self.engine.best_price("S")
        if bid is not None and ask is not None and bid < ask:
            self.reference_mid = (bid + ask) / (2 * PRICE_SCALE)

    def lob(self) -> np.ndarray:
        value = np.zeros((2, 100, 2), dtype=np.float32)
        for axis, side in enumerate(("S", "B")):
            for level, (price, quantity) in enumerate(self.engine.top_levels(side, depth=100)):
                value[axis, level] = price / PRICE_SCALE, quantity
        return value

    def full_lob(self) -> list:
        return [[[price / PRICE_SCALE, quantity] for price, quantity in self.engine.top_levels(side)]
                for side in ("S", "B")]

    def conditioning_state(self, first_delta_time: float) -> np.ndarray:
        self._refresh_mid()
        bid, ask = self.engine.best_price("B"), self.engine.best_price("S")
        return np.asarray([self.reference_mid, (bid or 0) / PRICE_SCALE, (ask or 0) / PRICE_SCALE,
                           self.seconds + first_delta_time - 34200, self.open_mid,
                           self.reference_mid / self.open_mid - 1], dtype=np.float32)

    def apply(self, order: Order) -> bool:
        next_seconds = self.seconds + order.delta_time_seconds
        rounded = round(next_seconds * 1000) / 1000
        if not self.session[0] <= rounded < self.session[1]:
            return False
        self.engine.process(S1Action(time_text(next_seconds), order.action, order.side,
                                     order.price_int, order.volume))
        self.seconds = next_seconds
        self._refresh_mid()
        return True

    def to_pack(self, pending: list[Order]) -> dict:
        return {"format": "m3_inference_input_v1", "market": self.engine.market,
                "date": self.engine.trade_date, "security_id": self.engine.security_id,
                "clock_seconds": self.seconds, "open_mid": self.open_mid,
                "reference_mid": self.reference_mid, "lob": self.lob().tolist(),
                "full_lob": self.full_lob(), "orders": [x.to_dict() for x in pending]}
