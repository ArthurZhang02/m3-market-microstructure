"""Legalize continuous decoded order features into tick/lot-gridded orders.

Lifted near-verbatim from vq_order_model.order_reconstruction.legalize --
the single most reused numerical kernel in the original project. Semantics
are intentionally identical: out-of-range decoded values are CLIPPED into
plausible orders rather than rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import numpy as np


@dataclass(frozen=True)
class LegalizationConfig:
    tick_size: float = 0.01
    lot_size: int = 1
    max_price_multiplier: float = 5.0
    max_log_volume: float = 20.0
    max_delta_time_seconds: float = 3600.0


@dataclass(frozen=True)
class LegalizedOrders:
    price: np.ndarray
    volume: np.ndarray
    action: np.ndarray
    side: np.ndarray
    delta_time_seconds: np.ndarray
    event_time_seconds: np.ndarray
    price_anchor: str


def _round_to_tick(values: np.ndarray, tick_size: float) -> np.ndarray:
    tick = float(tick_size)
    if tick <= 0.0:
        raise ValueError("tick_size must be positive")
    return (np.rint(values / tick) * tick).astype(np.float32, copy=False)


def _round_volume(log_volume: np.ndarray, lot_size: int, max_log_volume: float) -> np.ndarray:
    lot = max(1, int(lot_size))
    clipped = np.clip(np.asarray(log_volume, dtype=np.float32), 0.0, float(max_log_volume))
    raw = np.expm1(clipped)
    rounded = np.maximum(lot, np.rint(raw / lot).astype(np.int64) * lot)
    return rounded.astype(np.int64, copy=False)


def infer_open_price(mid_price: float, ret_open_day: float) -> float:
    denom = 1.0 + float(ret_open_day)
    if not np.isfinite(denom) or abs(denom) < 1e-8:
        return float(mid_price)
    return float(mid_price) / denom


def resolve_open_price(
    *,
    initial_mid_price: float,
    open_mid_price: float | None = None,
    ret_open_day: float | None = None,
) -> float:
    if open_mid_price is not None and np.isfinite(float(open_mid_price)) and float(open_mid_price) > 0.0:
        return float(open_mid_price)
    if ret_open_day is not None:
        return infer_open_price(float(initial_mid_price), float(ret_open_day))
    return float(initial_mid_price)


def open_only_features_to_six(
    features: np.ndarray,
    *,
    relative_mid: np.ndarray | None = None,
    fill_relative_mid: float = 0.0,
) -> np.ndarray:
    array = np.asarray(features, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"features must have shape [T,F], got {array.shape}")
    if array.shape[-1] == 6:
        return array
    if array.shape[-1] != 5:
        raise ValueError(f"features must have 5 open-only or 6 full fields, got {array.shape}")
    out = np.empty((array.shape[0], 6), dtype=np.float32)
    if relative_mid is None:
        out[:, 0] = float(fill_relative_mid)
    else:
        rel_mid = np.asarray(relative_mid, dtype=np.float32).reshape(-1)
        if rel_mid.shape[0] != array.shape[0]:
            raise ValueError(f"relative_mid length {rel_mid.shape[0]} does not match features length {array.shape[0]}")
        out[:, 0] = rel_mid
    out[:, 1] = array[:, 0]
    out[:, 2] = array[:, 1]
    out[:, 3] = array[:, 2]
    out[:, 4] = array[:, 3]
    out[:, 5] = array[:, 4]
    return out


def mid_price_from_features(
    features: np.ndarray,
    *,
    initial_mid_price: float,
    open_mid_price: float | None = None,
    ret_open_day: float | None = None,
) -> np.ndarray:
    array = np.asarray(features, dtype=np.float32)
    if array.ndim == 2 and array.shape[-1] == 5:
        raise ValueError("open-only 5D features do not contain relative_mid_price; cannot infer mid price directly")
    if array.ndim != 2 or array.shape[-1] != 6:
        raise ValueError(f"features must have shape [T, 6], got {array.shape}")
    open_price = resolve_open_price(
        initial_mid_price=float(initial_mid_price),
        open_mid_price=open_mid_price,
        ret_open_day=ret_open_day,
    )
    event_price = float(open_price) * (1.0 + array[:, 1].astype(np.float64))
    denom = 1.0 + array[:, 0].astype(np.float64)
    mid = np.divide(
        event_price,
        denom,
        out=np.full_like(event_price, float(initial_mid_price), dtype=np.float64),
        where=np.isfinite(denom) & (np.abs(denom) > 1e-8),
    )
    mid = np.nan_to_num(mid, nan=float(initial_mid_price), posinf=float(initial_mid_price), neginf=float(initial_mid_price))
    return mid.astype(np.float32, copy=False)


def legalize_features(
    features: np.ndarray,
    *,
    initial_mid_price: float,
    open_mid_price: float | None = None,
    ret_open_day: float | None = None,
    price_anchor: tp.Literal["mid", "open"],
    config: LegalizationConfig = LegalizationConfig(),
) -> LegalizedOrders:
    array = np.asarray(features, dtype=np.float32)
    if array.ndim == 2 and array.shape[-1] == 5:
        if price_anchor != "open":
            raise ValueError("open-only 5D features can only be legalized with price_anchor='open'")
        array = open_only_features_to_six(array)
    if array.ndim != 2 or array.shape[-1] != 6:
        raise ValueError(f"features must have shape [T, 6], got {array.shape}")
    if not np.isfinite(float(initial_mid_price)) or float(initial_mid_price) <= 0.0:
        raise ValueError(f"initial_mid_price must be positive, got {initial_mid_price}")

    relative_mid = array[:, 0]
    relative_open = array[:, 1]
    if price_anchor == "mid":
        reference = float(initial_mid_price)
        relative_price = relative_mid
    elif price_anchor == "open":
        reference = resolve_open_price(
            initial_mid_price=float(initial_mid_price),
            open_mid_price=open_mid_price,
            ret_open_day=ret_open_day,
        )
        relative_price = relative_open
    else:
        raise ValueError(f"Unknown price_anchor={price_anchor!r}")

    max_multiplier = max(1.0, float(config.max_price_multiplier))
    raw_price = reference * (1.0 + relative_price.astype(np.float64))
    raw_price = np.nan_to_num(raw_price, nan=reference, posinf=reference * max_multiplier, neginf=float(config.tick_size))
    raw_price = np.clip(raw_price, float(config.tick_size), reference * max_multiplier)
    price = _round_to_tick(raw_price.astype(np.float32), float(config.tick_size))

    volume = _round_volume(array[:, 2], int(config.lot_size), float(config.max_log_volume))
    delta_time = np.clip(
        np.nan_to_num(array[:, 3], nan=0.0, posinf=float(config.max_delta_time_seconds), neginf=0.0),
        0.0,
        float(config.max_delta_time_seconds),
    ).astype(np.float32, copy=False)
    action = (np.rint(array[:, 4]).astype(np.int64) != 0).astype(np.int8, copy=False)
    side = np.clip(np.rint(array[:, 5]).astype(np.int64), 0, 1).astype(np.int8, copy=False)
    event_time = np.cumsum(delta_time, dtype=np.float64).astype(np.float32, copy=False)
    return LegalizedOrders(
        price=price.astype(np.float32, copy=False),
        volume=volume,
        action=action,
        side=side,
        delta_time_seconds=delta_time,
        event_time_seconds=event_time,
        price_anchor=price_anchor,
    )
