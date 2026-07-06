from __future__ import annotations

from dataclasses import dataclass
import typing as tp

import numpy as np
import torch

from vq_order_model.vq_tokenizer2.config import CONTINUOUS_FEATURES


@dataclass(frozen=True)
class FeatureClipStats:
    feature_order: tuple[str, ...]
    lower_quantile: float
    upper_quantile: float
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    sample_count: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.lower) != len(self.feature_order) or len(self.upper) != len(self.feature_order):
            raise ValueError("clip lower/upper lengths must match feature_order")
        if len(self.sample_count) != len(self.feature_order):
            raise ValueError("sample_count length must match feature_order")
        if not 0.0 <= float(self.lower_quantile) < float(self.upper_quantile) <= 1.0:
            raise ValueError("Expected 0 <= lower_quantile < upper_quantile <= 1")

    def to_dict(self) -> dict[str, tp.Any]:
        return {
            "kind": "vq_order_feature_clip_stats",
            "feature_order": list(self.feature_order),
            "lower_quantile": float(self.lower_quantile),
            "upper_quantile": float(self.upper_quantile),
            "lower": [float(item) for item in self.lower],
            "upper": [float(item) for item in self.upper],
            "sample_count": [int(item) for item in self.sample_count],
        }

    @classmethod
    def from_dict(cls, payload: tp.Mapping[str, tp.Any]) -> "FeatureClipStats":
        feature_order = tuple(str(item) for item in payload["feature_order"])
        return cls(
            feature_order=feature_order,
            lower_quantile=float(payload["lower_quantile"]),
            upper_quantile=float(payload["upper_quantile"]),
            lower=tuple(float(item) for item in payload["lower"]),
            upper=tuple(float(item) for item in payload["upper"]),
            sample_count=tuple(int(item) for item in payload.get("sample_count", [0] * len(feature_order))),
        )


def _clip_bounds_for_tokenizer2(clip_stats: FeatureClipStats) -> tuple[np.ndarray, np.ndarray]:
    source_order = list(clip_stats.feature_order)
    lower: list[float] = []
    upper: list[float] = []
    for name in CONTINUOUS_FEATURES:
        if name not in source_order:
            raise ValueError(f"Feature clip stats do not contain {name!r}: {clip_stats.feature_order}")
        index = source_order.index(name)
        lower.append(float(clip_stats.lower[index]))
        upper.append(float(clip_stats.upper[index]))
    return np.asarray(lower, dtype=np.float32), np.asarray(upper, dtype=np.float32)


def clip_tokenizer2_features_array(features: np.ndarray, clip_stats: FeatureClipStats) -> np.ndarray:
    array = np.asarray(features, dtype=np.float32).copy()
    lower, upper = _clip_bounds_for_tokenizer2(clip_stats)
    array[..., : len(CONTINUOUS_FEATURES)] = np.clip(array[..., : len(CONTINUOUS_FEATURES)], lower, upper)
    return array


def clip_tokenizer2_features_tensor(features: torch.Tensor, clip_stats: FeatureClipStats) -> torch.Tensor:
    lower_np, upper_np = _clip_bounds_for_tokenizer2(clip_stats)
    lower = torch.as_tensor(lower_np, dtype=features.dtype, device=features.device)
    upper = torch.as_tensor(upper_np, dtype=features.dtype, device=features.device)
    clipped = features.clone()
    clipped[..., : len(CONTINUOUS_FEATURES)] = torch.maximum(
        torch.minimum(clipped[..., : len(CONTINUOUS_FEATURES)], upper),
        lower,
    )
    return clipped
