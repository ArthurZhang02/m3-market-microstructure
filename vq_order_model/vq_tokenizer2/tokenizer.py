from __future__ import annotations

from pathlib import Path
import typing as tp

import numpy as np
import torch

from vq_order_model.vq_tokenizer2.config import CONTINUOUS_FEATURES, FEATURE_ORDER, Tokenizer2Config
from vq_order_model.vq_tokenizer2.data import (
    FeatureClipStats,
    clip_tokenizer2_features_array,
    clip_tokenizer2_features_tensor,
)
from vq_order_model.vq_tokenizer2.model import TickAwareVQOrderTokenizer


def checkpoint_has_time_head(state_dict: tp.Mapping[str, tp.Any]) -> bool:
    return any(str(key).startswith("time_head.") for key in state_dict)


def infer_decode_time_mode(payload: tp.Mapping[str, tp.Any]) -> str:
    decode_policy = payload.get("decode_policy", {})
    if isinstance(decode_policy, dict) and "time_mode" in decode_policy:
        mode = str(decode_policy["time_mode"])
        if mode in {"reconstruction", "zero_inflated"}:
            return mode
    train_args = payload.get("train_args", {})
    if isinstance(train_args, dict):
        zero_weight = float(train_args.get("time_zero_weight", 0.0))
        positive_weight = float(train_args.get("time_positive_weight", 0.0))
        if zero_weight <= 0.0 and positive_weight <= 0.0:
            return "reconstruction"
    return "zero_inflated"


class TickAwareTokenizerBundle:
    def __init__(
        self,
        *,
        model: TickAwareVQOrderTokenizer,
        feature_clip: FeatureClipStats | None = None,
        checkpoint_path: str | Path | None = None,
        time_zero_threshold: float = 0.5,
        decode_time_mode: str = "zero_inflated",
    ) -> None:
        self.model = model
        self.feature_clip = feature_clip
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None
        self.time_zero_threshold = float(time_zero_threshold)
        if decode_time_mode not in {"reconstruction", "zero_inflated"}:
            raise ValueError(f"Unknown decode_time_mode={decode_time_mode!r}")
        self.decode_time_mode = str(decode_time_mode)

    @property
    def config(self) -> Tokenizer2Config:
        return self.model.config

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        device: str | torch.device | None = None,
    ) -> "TickAwareTokenizerBundle":
        resolved = Path(checkpoint_path).expanduser().resolve()
        payload = torch.load(resolved, map_location=map_location)
        model_state = payload["model_state_dict"]
        config_payload = dict(payload["model_config"])
        if "use_zero_time_head" not in config_payload:
            config_payload["use_zero_time_head"] = checkpoint_has_time_head(model_state)
        config = Tokenizer2Config.from_dict(config_payload)
        model = TickAwareVQOrderTokenizer(config)
        model.load_state_dict(model_state)
        target_device = torch.device(device) if device is not None else torch.device(map_location)
        model.to(target_device)
        model.eval()
        feature_clip_payload = payload.get("feature_clip")
        feature_clip = FeatureClipStats.from_dict(feature_clip_payload) if isinstance(feature_clip_payload, dict) else None
        decode_policy = payload.get("decode_policy", {})
        time_zero_threshold = float(decode_policy.get("time_zero_threshold", 0.5))
        decode_time_mode = infer_decode_time_mode(payload)
        return cls(
            model=model,
            feature_clip=feature_clip,
            checkpoint_path=resolved,
            time_zero_threshold=time_zero_threshold,
            decode_time_mode=decode_time_mode,
        )

    def normalize(self, raw_features: np.ndarray) -> np.ndarray:
        return np.asarray(raw_features, dtype=np.float32)

    def denormalize(self, normalized_features: np.ndarray) -> np.ndarray:
        return np.asarray(normalized_features, dtype=np.float32)

    def clip_features(self, features: np.ndarray) -> np.ndarray:
        if self.feature_clip is None:
            return np.asarray(features, dtype=np.float32)
        return clip_tokenizer2_features_array(features, self.feature_clip)

    @torch.no_grad()
    def encode(
        self,
        features: np.ndarray | torch.Tensor,
        *,
        already_normalized: bool = True,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        target_device = torch.device(device) if device is not None else next(self.model.parameters()).device
        if isinstance(features, np.ndarray):
            array = features.astype(np.float32, copy=False)
            if not already_normalized:
                array = self.normalize(array)
            array = self.clip_features(array)
            tensor = torch.from_numpy(array)
        else:
            tensor = features.detach()
            if not already_normalized:
                normalized = self.normalize(tensor.cpu().numpy())
                tensor = torch.from_numpy(normalized)
            if self.feature_clip is not None:
                tensor = clip_tokenizer2_features_tensor(tensor.to(dtype=torch.float32), self.feature_clip)
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        return self.model.encode_codes(tensor.to(device=target_device, dtype=torch.float32)).cpu()

    @torch.no_grad()
    def decode(
        self,
        codes: np.ndarray | torch.Tensor,
        *,
        denormalize: bool = False,
        time_mode: str | None = None,
        device: str | torch.device | None = None,
    ) -> dict[str, np.ndarray]:
        target_device = torch.device(device) if device is not None else next(self.model.parameters()).device
        tensor = torch.as_tensor(codes, dtype=torch.long, device=target_device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        preds = self.model.decode_codes(tensor)
        continuous = preds["continuous"].detach().cpu().numpy().astype(np.float32, copy=False)
        resolved_time_mode = str(time_mode or self.decode_time_mode)
        if resolved_time_mode not in {"reconstruction", "zero_inflated"}:
            raise ValueError(f"Unknown time_mode={resolved_time_mode!r}")
        if resolved_time_mode == "zero_inflated":
            if "time" not in preds:
                raise ValueError("This tokenizer checkpoint has no zero-inflated time head")
            zero_prob = torch.sigmoid(preds["time"]["zero_logit"]).detach().cpu().numpy()
            positive_dt = preds["time"]["positive_delta_time"].detach().cpu().numpy().astype(np.float32, copy=False)
            continuous[..., 2] = np.where(zero_prob >= float(self.time_zero_threshold), 0.0, positive_dt).astype(
                np.float32,
                copy=False,
            )
        action = preds["action_logits"].argmax(dim=-1).detach().cpu().numpy().astype(np.int64, copy=False)
        side = preds["side_logits"].argmax(dim=-1).detach().cpu().numpy().astype(np.int64, copy=False)
        features = np.concatenate(
            [continuous, action[..., None].astype(np.float32), side[..., None].astype(np.float32)],
            axis=-1,
        )
        if denormalize:
            features = self.denormalize(features)
        return {
            "features": features,
            "feature_order": np.asarray(FEATURE_ORDER, dtype=np.str_),
            "continuous": features[..., : len(CONTINUOUS_FEATURES)],
            "action": action,
            "side": side,
            "decode_time_mode": np.asarray(resolved_time_mode, dtype=np.str_),
        }


def load_tokenizer(
    checkpoint_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    device: str | torch.device | None = None,
) -> TickAwareTokenizerBundle:
    return TickAwareTokenizerBundle.load(checkpoint_path, map_location=map_location, device=device)
