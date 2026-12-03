"""Prices at the matching boundary are integers in millionths of one yuan."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math

PRICE_SCALE = 1_000_000
TICK_INT = 10_000
WINDOW = 1024


def validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 1023:
        raise ValueError("k must be an integer in 1..1023")
    return k


def price_int(value) -> int:
    number = Decimal(str(value)) * PRICE_SCALE
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Invalid CNY price: {value!r}")
    return int(number)


def price_text(value: int) -> str:
    return format(Decimal(value) / PRICE_SCALE, "f")


def time_seconds(text: str) -> float:
    hour, minute, second = text.strip().split(":")
    result = int(hour) * 3600 + int(minute) * 60 + float(second)
    if not math.isfinite(result) or not 0 <= result < 86400:
        raise ValueError(f"Invalid time: {text!r}")
    return result


def time_text(seconds: float) -> str:
    milliseconds = int(round(seconds * 1000))
    hour, remainder = divmod(milliseconds, 3_600_000)
    minute, remainder = divmod(remainder, 60_000)
    second, ms = divmod(remainder, 1000)
    return f"{hour:02d}:{minute:02d}:{second:02d}.{ms:03d}"


def continuous_session(seconds: float) -> tuple[float, float]:
    for start, end in ((34200.0, 41400.0), (46800.0, 53820.0)):
        if start <= seconds < end:
            return start, end
    raise ValueError(f"Window must start in continuous trading: {time_text(seconds)}")


@dataclass(frozen=True)
class Order:
    delta_time_seconds: float
    action: str
    side: str
    price_int: int
    volume: int
    source: str = "observed"

    def __post_init__(self):
        if not math.isfinite(self.delta_time_seconds) or self.delta_time_seconds < 0:
            raise ValueError("Order delta time must be finite and nonnegative")
        if self.action not in ("ADD", "CANCEL") or self.side not in ("B", "S"):
            raise ValueError("Expected action ADD/CANCEL and side B/S")
        if not isinstance(self.price_int, int) or self.price_int <= 0 or self.price_int % TICK_INT:
            raise ValueError("A-share order price must be positive and on the CNY 0.01 grid")
        if not isinstance(self.volume, int) or self.volume <= 0:
            raise ValueError("Order volume must be a positive integer number of shares")

    @classmethod
    def from_dict(cls, value: dict) -> "Order":
        volume = Decimal(str(value["volume"]))
        if volume != volume.to_integral_value():
            raise ValueError("Fractional shares are not supported")
        return cls(float(value["delta_time_seconds"]), str(value["action"]),
                   str(value["side"]), price_int(value["price"]), int(volume),
                   str(value.get("source", "observed")))

    def to_dict(self) -> dict:
        return {"delta_time_seconds": self.delta_time_seconds, "action": self.action,
                "side": self.side, "price": price_text(self.price_int),
                "volume": self.volume, "source": self.source}
